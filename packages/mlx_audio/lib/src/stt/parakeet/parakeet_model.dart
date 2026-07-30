/// Parakeet-TDT model shell: preprocess + encoder + predict/joint networks,
/// checkpoint loading, `encode`, and the TDT greedy decode.
///
/// Dart port of the `ParakeetModel.swift` loading path (`fromDirectory`,
/// `remapKey`, `sanitize`, the post-load dtype cast) for the TDT variant only,
/// plus the greedy decode loop: [ParakeetTdtModel.decodeTDTSerial] (with
/// `tdtStep` in nemo_decoding.dart) is what [ParakeetTdtModel.generate] runs
/// after `encode`.
///
/// `fromDirectory` parses a scrubbed NeMo `config.json`, merges every
/// `*.safetensors` shard, remaps the raw checkpoint keys to this port's
/// registered names, strict-updates the module tree, then casts float params to
/// [computeDtype]. The remap is the whole point: real NeMo checkpoints store the
/// subsampling stack as a flat `encoder.pre_encode.conv.N` list and the joint
/// output linear as `joint.joint_net.2.*`, which must be rewritten to
/// `conv0`/`depthwise_layers.N`/`pointwise_layers.N` and `joint.joint_net.*`.
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../../core/generation.dart';
import '../stt_model.dart';
import 'nemo_alignment.dart';
import 'nemo_decoding.dart';
import 'nemo_layers.dart';
import 'parakeet_audio.dart';
import 'parakeet_conformer.dart';
import 'parakeet_config.dart';
import 'parakeet_tokenizer.dart';

/// The output of [ParakeetTdtModel.encode]: encoder features `[1, T', D]` and
/// the (subsampled) valid length `[1]` (int32). Call [dispose] when done.
class EncodeResult {
  EncodeResult(this.encoded, this.length);

  final MlxArray encoded;
  final MlxArray length;

  void dispose() {
    encoded.dispose();
    length.dispose();
  }
}

/// A Parakeet-TDT model: log-mel preprocess → Conformer encoder → RNN-T predict
/// + joint networks. Construct via [fromDirectory].
class ParakeetTdtModel extends Module implements SttModel {
  ParakeetTdtModel._(
    ParakeetTdtConfig config,
    this.computeDtype, {
    QuantizationContext quant = QuantizationContext.none,
  }) : preprocessConfig = config.preprocessor,
       encoderConfig = config.encoder,
       vocabulary = config.joint.vocabulary,
       durations = config.decoding.durations,
       maxSymbols = config.decoding.greedy?.maxSymbols,
       blankTokenId = config.joint.vocabulary.length {
    child(
      'encoder',
      ConformerEncoder(config.encoder, quant: quant, path: 'encoder'),
    );
    child(
      'decoder',
      PredictNetwork(config.decoder, quant: quant, path: 'decoder'),
    );
    final joint = child(
      'joint',
      JointNetwork(config.joint, quant: quant, path: 'joint'),
    );

    // blankTokenId = vocabulary.count (NeMo convention); num_classes must agree.
    if (config.joint.numClasses != vocabulary.length) {
      throw ParakeetConfigException(
        'Parakeet joint num_classes (${config.joint.numClasses}) must equal the '
        'vocabulary size (${vocabulary.length}).',
      );
    }
    // TDT: the joint carries one extra output per duration bin.
    if (config.joint.numExtraOutputs != durations.length) {
      throw ParakeetConfigException(
        'Parakeet joint num_extra_outputs (${config.joint.numExtraOutputs}) must '
        'equal the TDT duration count (${durations.length}).',
      );
    }
    final expectedJointOut = vocabulary.length + 1 + durations.length;
    if (joint.numClasses != expectedJointOut) {
      throw ParakeetConfigException(
        'Parakeet joint output dim (${joint.numClasses}) must equal '
        'vocab + 1 + durations (= $expectedJointOut).',
      );
    }
  }

  final PreprocessConfig preprocessConfig;
  final EncoderConfig encoderConfig;
  final List<String> vocabulary;
  final List<int> durations;
  final int? maxSymbols;

  /// The blank token id (`vocabulary.count`), also the predict-net pad row.
  final int blankTokenId;

  /// Compute dtype applied to float params after load and to encoder features.
  final DType computeDtype;
  bool _closed = false;

  @override
  bool get isClosed => _closed;

  @override
  void close() {
    if (_closed) return;
    _closed = true;
    final owned = Set<MlxArray>.identity()..addAll(parameters().values);
    for (final parameter in owned) {
      parameter.dispose();
    }
    clearCache();
  }

  ConformerEncoder get encoder => childOf('encoder')! as ConformerEncoder;
  PredictNetwork get predictNetwork => childOf('decoder')! as PredictNetwork;
  JointNetwork get jointNetwork => childOf('joint')! as JointNetwork;

  /// The front-end sample rate (Hz) [generate] expects (`SttModel`).
  @override
  int get sampleRate => preprocessConfig.sampleRate;

  /// Loads a TDT model from [dir] (`config.json` + one or more `*.safetensors`).
  ///
  /// Float params are cast to [computeDtype] after the strict update (a bf16
  /// checkpoint becomes f32 by default). Throws if the strict update finds any
  /// missing or unexpected key — i.e. if the remap does not fully reconcile the
  /// checkpoint keys with the registered names.
  static Future<ParakeetTdtModel> fromDirectory(
    Directory dir, {
    DType computeDtype = DType.float32,
  }) async {
    final configText = await File('${dir.path}/config.json').readAsString();
    final config = ParakeetTdtConfig.parse(configText);

    // Merge every *.safetensors shard (later shards win on key collision).
    final shards =
        dir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.safetensors'))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    if (shards.isEmpty) {
      throw ParakeetConfigException(
        'No .safetensors weights found in ${dir.path}.',
      );
    }
    final weights = <String, MlxArray>{};
    for (final shard in shards) {
      weights.addAll(loadSafetensors(shard.path));
    }

    // Remap raw checkpoint keys to registered names; drop filtered keys.
    final sanitized = <String, MlxArray>{};
    for (final entry in weights.entries) {
      final remapped = remapKey(entry.key);
      if (remapped == null) {
        entry.value.dispose();
        continue;
      }
      sanitized[remapped] = entry.value;
    }

    // Quantized checkpoints (Swift-faithful path): the `.scales` presence in the
    // REMAPPED map is the per-layer quantize gate, so the context must exist
    // before construction (construction-time selection, not a post-load swap).
    final quant = config.isQuantized
        ? QuantizationContext.fromWeights(
            sanitized,
            config: config.quantization,
          )
        : QuantizationContext.none;
    final model = ParakeetTdtModel._(config, computeDtype, quant: quant);
    if (quant.isActive) validateQuantizedWeights(sanitized);

    model.update(sanitized, strict: true);

    // Cast float params to computeDtype (bf16 checkpoint -> f32). Non-float
    // params (e.g. packed quantized) and already-matching params pass through.
    final casted = <String, MlxArray>{};
    model.parameters().forEach((key, value) {
      if (_isFloat(value.dtype) && value.dtype != computeDtype) {
        casted[key] = value.astype(computeDtype);
      } else {
        casted[key] = value;
      }
    });
    model.update(casted, strict: true);

    return model;
  }

  /// Encodes mono 16 kHz [audio16k] into encoder features `[1, T', D]` and the
  /// subsampled valid length. Disposes all intermediates.
  EncodeResult encode(Float32List audio16k) {
    final mel = parakeetLogMel(audio16k, preprocessConfig);
    final melCast = mel.astype(computeDtype);
    mel.dispose();
    final (encoded, length) = encoder(melCast);
    melCast.dispose();
    return EncodeResult(encoded, length);
  }

  /// Default generation parameters, mirroring `ParakeetModel.defaultGenerationParameters`
  /// (ParakeetModel.swift:58). The greedy path applies
  /// [SttGenerateParameters.maxTokens]; Parakeet remains English-only and the
  /// sampling/chunking fields are retained for interface parity.
  SttGenerateParameters get defaultGenerationParameters =>
      const SttGenerateParameters(
        maxTokens: 8192,
        temperature: 0.0,
        topP: 0.95,
        topK: 0,
        verbose: false,
        language: 'en',
        chunkDuration: 1200.0,
        minChunkDuration: 1.0,
      );

  /// Transcribes mono 16 kHz [audio16k]: `encode → decodeTDTSerial → tokenizer →
  /// alignment → SttOutput`. Single whole-clip chunk (the Swift `chunkDuration
  /// <= 0` path); no streaming/long-form chunking. Disposes all intermediates.
  @override
  SttOutput generate(
    Float32List audio16k, {
    SttGenerateParameters? params,
    GenerationCancellationToken? cancellationToken,
    void Function(GenerationProgress progress)? onProgress,
  }) {
    _ensureOpen();
    final p = params ?? defaultGenerationParameters;
    cancellationToken?.throwIfCancelled();
    onProgress?.call(
      const GenerationProgress(
        stage: GenerationStage.preparing,
        completed: 0,
        total: 1,
      ),
    );

    final enc = encode(audio16k);
    List<NemoAlignedToken> hypothesis;
    try {
      cancellationToken?.throwIfCancelled();
      onProgress?.call(
        const GenerationProgress(
          stage: GenerationStage.encoding,
          completed: 1,
          total: 1,
        ),
      );
      // Mirror the Swift `eval(batchFeatures, lengths)` before the decode loop.
      eval(<MlxArray>[enc.encoded, enc.length]);
      final maxLength = enc.length.itemInt();
      hypothesis = decodeTDTSerial(
        enc.encoded,
        maxLength,
        maxTokens: p.maxTokens,
        cancellationToken: cancellationToken,
        onProgress: onProgress,
      );
    } finally {
      enc.dispose();
    }

    final sentences = NemoAlignment.tokensToSentences(hypothesis);
    final result = NemoAlignment.sentencesToResult(sentences);

    final segments = <TranscriptionSegment>[
      for (final s in result.sentences)
        TranscriptionSegment(
          start: s.start,
          end: s.end,
          text: s.text,
          tokens: <AlignedToken>[
            for (final tk in s.tokens)
              AlignedToken(
                id: tk.id,
                text: tk.text,
                start: tk.start,
                end: tk.end,
              ),
          ],
        ),
    ];

    final output = SttOutput(
      text: result.text,
      segments: segments,
      language: defaultGenerationParameters.language,
    );
    onProgress?.call(
      const GenerationProgress(
        stage: GenerationStage.completed,
        completed: 1,
        total: 1,
      ),
    );
    return output;
  }

  /// Greedy TDT decode over the whole clip. Port of
  /// `ParakeetModel.decodeTDTSerial` (ParakeetModel.swift:389, B=1).
  ///
  /// Per encoder frame `t`: embed [lastToken] (blank-init) → [PredictNetwork.step]
  /// → [JointNetwork] on frame `t` → argmax-split the joint output at the blank
  /// boundary into (token, decisionIndex) → [tdtStep]. On a non-blank token,
  /// commits the token and the new LSTM state and appends a [NemoAlignedToken]
  /// (unless it is a special piece). Time advances by `durations[decisionIndex]`
  /// (with the zero-duration + `maxSymbols` anti-stuck rule inside [tdtStep]).
  ///
  /// Eval cadence mirrors the Swift: the decision indices and the proposed
  /// hidden/cell are evaluated once per step (ParakeetModel.swift:424). Dispose
  /// discipline follows parakeet_conformer.dart — every per-step intermediate is
  /// released, and a superseded LSTM state is disposed the moment it is replaced.
  List<NemoAlignedToken> decodeTDTSerial(
    MlxArray encoded,
    int maxLength, {
    int? maxTokens,
    GenerationCancellationToken? cancellationToken,
    void Function(GenerationProgress progress)? onProgress,
  }) {
    final blank = blankTokenId;
    final numClasses = jointNetwork.numClasses;

    var lastToken = blank;
    final hypothesis = <NemoAlignedToken>[];

    var t = 0;
    var newSymbols = 0;
    var generatedTokens = 0;

    var (hidden, cell) = predictNetwork.zeroState(1);
    if (computeDtype != DType.float32) {
      final h = hidden.astype(computeDtype);
      hidden.dispose();
      hidden = h;
      final c = cell.astype(computeDtype);
      cell.dispose();
      cell = c;
    }
    var currentToken = MlxArray.fromInt32(
      Int32List.fromList(<int>[lastToken]),
      <int>[1, 1],
    );

    try {
      while (t < maxLength &&
          (maxTokens == null || generatedTokens < maxTokens)) {
        cancellationToken?.throwIfCancelled();
        onProgress?.call(
          GenerationProgress(
            stage: GenerationStage.decoding,
            completed: t,
            total: maxLength,
          ),
        );
        final frame = encoded.sliceAxis(1, begin: t, end: t + 1); // [1, 1, D]
        final (pred, (hNew, cNew)) = predictNetwork.step(
          currentToken,
          hidden,
          cell,
          blankId: blank,
        );
        final logits = jointNetwork(frame, pred); // [1, 1, 1, numClasses]
        frame.dispose();
        pred.dispose();

        final flat = logits.reshaped(<int>[numClasses]);
        logits.dispose();
        final tokenLogits = flat.sliceAxis(0, begin: 0, end: blank + 1);
        final durationLogits = flat.sliceAxis(0, begin: blank + 1);
        flat.dispose();
        final tokenArg = argMax(tokenLogits).astype(DType.int32);
        final durArg = argMax(durationLogits).astype(DType.int32);
        tokenLogits.dispose();
        durationLogits.dispose();

        // Eval the step's decisions + proposed state together (Swift cadence).
        eval(<MlxArray>[tokenArg, durArg, hNew, cNew]);
        final token = tokenArg.itemInt();
        final decisionIndex = durArg.itemInt();
        tokenArg.dispose();
        durArg.dispose();

        final step = tdtStep(
          predictedToken: token,
          blankToken: blank,
          decisionIndex: decisionIndex,
          durations: durations,
          time: t,
          newSymbols: newSymbols,
          maxSymbols: maxSymbols,
        );

        if (token != blank) {
          generatedTokens++;
          lastToken = token;
          // Adopt the proposed state; release the superseded one.
          hidden.dispose();
          cell.dispose();
          hidden = hNew;
          cell = cNew;
          currentToken.dispose();
          currentToken = MlxArray.fromInt32(
            Int32List.fromList(<int>[lastToken]),
            <int>[1, 1],
          );

          if (!ParakeetTokenizer.isSpecialToken(token, vocabulary)) {
            hypothesis.add(
              NemoAlignedToken(
                id: token,
                text: ParakeetTokenizer.decode(<int>[token], vocabulary),
                start: _frameTimeSeconds(t),
                duration: _frameTimeSeconds(step.jump),
              ),
            );
          }
        } else {
          // Blank: the proposed state is discarded; keep the prior state.
          hNew.dispose();
          cNew.dispose();
        }

        t = step.nextTime;
        newSymbols = step.nextNewSymbols;
      }
      return hypothesis;
    } finally {
      hidden.dispose();
      cell.dispose();
      currentToken.dispose();
    }
  }

  void _ensureOpen() {
    if (_closed) {
      throw StateError('ParakeetTdtModel is closed.');
    }
  }

  /// Seconds at encoder-frame index [frameIndex]:
  /// `frameIndex · subsamplingFactor · hopLength / sampleRate`
  /// (`ParakeetModel.frameTimeSeconds`, ParakeetModel.swift:811). Frame duration
  /// is derived from config, not hard-coded.
  double _frameTimeSeconds(int frameIndex) =>
      frameIndex *
      encoderConfig.subsamplingFactor *
      preprocessConfig.hopLength /
      preprocessConfig.sampleRate;

  static bool _isFloat(DType d) =>
      d == DType.float16 ||
      d == DType.float32 ||
      d == DType.float64 ||
      d == DType.bfloat16;

  /// Rewrites a raw NeMo checkpoint key to this port's registered name, or
  /// returns null to drop it. Port of `ParakeetModel.remapKey` for the TDT
  /// variant.
  ///
  /// Diff vs the Swift: the Swift also renames `.pos_bias_u`→`.posBiasU` and
  /// `.pos_bias_v`→`.posBiasV` to serve its camelCase `@ModuleInfo` names. This
  /// port registers the checkpoint-native snake_case `pos_bias_u`/`pos_bias_v`
  /// (see nemo_attention.dart), so that rule is intentionally omitted. The
  /// CTC-only `decoder.`→`ctc_decoder.` rule is also omitted (TDT-only loader).
  static String? remapKey(String key) {
    var newKey = key;

    // ConvASRDecoder list index -> single module path (CTC head; no-op for TDT).
    newKey = newKey.replaceAll('.decoder_layers.0.', '.decoder_layers.');

    // Joint net output linear is index 2 in the source list.
    newKey = newKey.replaceAll('joint.joint_net.2.', 'joint.joint_net.');

    // DwStridingSubsampling flat conv list:
    //   conv.0        -> conv0
    //   conv.(2 + 3n) -> depthwise_layers.n
    //   conv.(3 + 3n) -> pointwise_layers.n
    //   conv.(4 + 3n) -> ReLU placeholders (no params) -> skip if present.
    final converted = _remapPreEncodeConvListKey(newKey);
    if (converted != null) {
      newKey = converted;
    } else if (_shouldSkipPreEncodeConvListKey(newKey)) {
      return null;
    }

    return newKey;
  }

  static String? _remapPreEncodeConvListKey(String key) {
    final pieces = key.split('.');
    if (pieces.length < 5) return null;
    if (pieces[0] != 'encoder' ||
        pieces[1] != 'pre_encode' ||
        pieces[2] != 'conv') {
      return null;
    }
    final rawIndex = int.tryParse(pieces[3]);
    if (rawIndex == null) return null;

    final suffix = pieces.sublist(4).join('.');

    if (rawIndex == 0) {
      return 'encoder.pre_encode.conv0.$suffix';
    }
    if (rawIndex < 2) return null;

    final shifted = rawIndex - 2;
    final block = shifted ~/ 3;
    final mod = shifted % 3;

    if (mod == 0) {
      return 'encoder.pre_encode.depthwise_layers.$block.$suffix';
    }
    if (mod == 1) {
      return 'encoder.pre_encode.pointwise_layers.$block.$suffix';
    }
    return null;
  }

  static bool _shouldSkipPreEncodeConvListKey(String key) {
    final pieces = key.split('.');
    if (pieces.length < 5) return false;
    if (pieces[0] != 'encoder' ||
        pieces[1] != 'pre_encode' ||
        pieces[2] != 'conv') {
      return false;
    }
    final rawIndex = int.tryParse(pieces[3]);
    if (rawIndex == null || rawIndex < 2) return false;
    final shifted = rawIndex - 2;
    return shifted % 3 == 2;
  }
}
