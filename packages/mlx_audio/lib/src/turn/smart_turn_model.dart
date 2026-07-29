/// Smart Turn v3.2 endpoint classifier — port of `SmartTurn.swift` (the
/// vendored `mlx-audio-swift` model) plus `SmartTurnModel+Samples.swift`.
///
/// A Whisper-style audio encoder (mel 80 → conv frontend → 4 pre-norm layers,
/// 6 heads, dModel 384, ffn 1536, 400 learned positions) followed by an
/// attention-pooled MLP head that emits ONE sigmoid probability: "did the
/// speaker finish their turn?". [SmartTurnModel.predictEndpoint] is the whole
/// public surface; [SmartTurn.load] is the loader.
///
/// Registered parameter names ARE the sanitized checkpoint keys of
/// `mlx-community/smart-turn-v3` (the pin in `smart_turn_weights.dart`), so
/// [SmartTurnModel.sanitize] + a strict `update` binds all 79 tensors with no
/// further remapping. The checkpoint stores its tree twice over: layer WEIGHTS
/// under a bare `encoder.…` prefix and layer BIASES (plus the conv/embedding/
/// norm tensors) under `inner.encoder.…`, with the head under
/// `inner.classifier.N.…` / `pool_attention.N.…`. [SmartTurnModel.sanitize]
/// funnels both into one flat namespace exactly as the Swift `sanitize` does
/// — strip `inner.`, flatten the `Sequential` index dots (`classifier.0.` →
/// `classifier_0.`), transpose the PyTorch conv kernels, and drop any `val_*`
/// training leftovers.
///
/// REUSE — the encoder's self-attention is [WhisperAttention] from
/// `stt/whisper/whisper_layers.dart`, checked parameter-for-parameter against
/// `SmartTurnWhisperAttention` (SmartTurn.swift:31-71) before being reused:
/// same `q_proj`/`k_proj`/`v_proj`/`out_proj` registered names, same
/// bias-everywhere-but-`k_proj` policy (`kProjBias` defaults false in both),
/// and the same scale — the Swift divides the scores by `sqrt(headDim)`, the
/// reused layer passes `headDim^-0.5` to the fused SDPA kernel. The fused
/// kernel is the one deviation from the Swift's explicit
/// `softmax(matmul(q, k) / scale)`; it agrees to ~1e-6, four orders below the
/// parity gate (max |Δp| < 0.02).
///
/// Every intermediate MLX array is disposed eagerly (same convention as
/// `whisper_layers.dart`).
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../core/hf_hub.dart';
import '../stt/whisper/whisper_layers.dart' show WhisperAttention;
import 'smart_turn_config.dart';
import 'smart_turn_features.dart';
import 'smart_turn_weights.dart';

/// The GPU buffer-cache ceiling applied by [SmartTurn.load], in bytes.
///
/// Port of `GPU.set(cacheLimit: 64 * 1024 * 1024)` in `SmartTurnScorer.loadPinned`
/// (SmartTurnDetector.swift): a long-lived host process running small, bursty
/// 8 s windows must not let MLX's buffer pool balloon between them.
const int kSmartTurnGpuCacheLimitBytes = 64 * 1024 * 1024;

/// The warm-up window [SmartTurn.load] scores before returning: 1 s of digital
/// silence at the processor rate.
///
/// Port of `SmartTurnScorer.warmup()`. The first inference pays Metal kernel
/// JIT (~1.8 s observed on the Swift side, and the same on this port — see the
/// harness's `win_00` latency), so it is spent at load rather than at the first
/// live pause.
const double kSmartTurnWarmupSeconds = 1.0;

/// The result of one endpoint classification.
///
/// Port of `SmartTurnEndpointOutput` (SmartTurn.swift:21-29).
class SmartTurnEndpointOutput {
  const SmartTurnEndpointOutput({
    required this.prediction,
    required this.probability,
  });

  /// `1` when the turn is judged complete, `0` otherwise.
  ///
  /// The comparison is STRICT (`probability > threshold`), so a probability
  /// exactly on the threshold leaves the turn open — matching the Swift.
  final int prediction;

  /// The model's sigmoid output in `[0, 1]`.
  final double probability;

  /// Whether the turn is complete (`prediction == 1`).
  bool get isComplete => prediction == 1;

  @override
  String toString() => 'SmartTurnEndpointOutput(prediction: $prediction, '
      'probability: $probability)';
}

/// One pre-norm encoder block: self-attn (`self_attn_layer_norm` → attn → res)
/// then FFN (`final_layer_norm` → `fc2(gelu(fc1))` → res).
///
/// Port of `SmartTurnWhisperEncoderLayer` (SmartTurn.swift:73-100). Structurally
/// identical to `WhisperEncoderLayer`, which is NOT reused because it is
/// constructed from a `WhisperConfig`; the attention inside is.
class SmartTurnEncoderLayer extends Module {
  SmartTurnEncoderLayer(SmartTurnEncoderConfig config) {
    child(
      'self_attn',
      WhisperAttention(
        embedDim: config.dModel,
        numHeads: config.encoderAttentionHeads,
      ),
    );
    child('self_attn_layer_norm', LayerNorm(config.dModel));
    child('fc1', Linear(config.dModel, config.encoderFfnDim));
    child('fc2', Linear(config.encoderFfnDim, config.dModel));
    child('final_layer_norm', LayerNorm(config.dModel));
  }

  WhisperAttention get _selfAttn => childOf('self_attn')! as WhisperAttention;
  LayerNorm get _selfAttnLayerNorm =>
      childOf('self_attn_layer_norm')! as LayerNorm;
  Linear get _fc1 => childOf('fc1')! as Linear;
  Linear get _fc2 => childOf('fc2')! as Linear;
  LayerNorm get _finalLayerNorm => childOf('final_layer_norm')! as LayerNorm;

  /// Runs the block over [x] `[B, T, d]`. Does not dispose [x]; returns a fresh
  /// `[B, T, d]`.
  MlxArray call(MlxArray x) {
    final normed = _selfAttnLayerNorm(x);
    final (attnOut, k, v) = _selfAttn(normed, keyValueInput: normed);
    normed.dispose();
    k.dispose(); // the encoder keeps no KV cache
    v.dispose();
    final h = add(x, attnOut);
    attnOut.dispose();

    final ffNormed = _finalLayerNorm(h);
    final a = _fc1(ffNormed);
    ffNormed.dispose();
    final g = gelu(a);
    a.dispose();
    final f = _fc2(g);
    g.dispose();
    final out = add(h, f);
    h.dispose();
    f.dispose();
    return out;
  }
}

/// The Whisper-style audio encoder: `conv1` → gelu → `conv2` (stride 2) → gelu
/// → + learned `embed_positions` → pre-norm blocks → final `layer_norm`.
///
/// Port of `SmartTurnWhisperEncoder` (SmartTurn.swift:102-152). An `[80, 800]`
/// mel window becomes 400 encoder positions — exactly `maxSourcePositions`.
class SmartTurnEncoder extends Module {
  SmartTurnEncoder(this.config) {
    final d = config.dModel;
    child('conv1', Conv1d(config.numMelBins, d, 3, padding: 1));
    child('conv2', Conv1d(d, d, 3, stride: 2, padding: 1));
    child('embed_positions', Embedding(config.maxSourcePositions, d));
    children('layers', <SmartTurnEncoderLayer>[
      for (var i = 0; i < config.encoderLayers; i++)
        SmartTurnEncoderLayer(config),
    ]);
    child('layer_norm', LayerNorm(d));
  }

  final SmartTurnEncoderConfig config;

  Conv1d get _conv1 => childOf('conv1')! as Conv1d;
  Conv1d get _conv2 => childOf('conv2')! as Conv1d;
  Embedding get _embedPositions => childOf('embed_positions')! as Embedding;
  LayerNorm get _layerNorm => childOf('layer_norm')! as LayerNorm;

  List<SmartTurnEncoderLayer> get _layers => <SmartTurnEncoderLayer>[
        for (var i = 0; i < config.encoderLayers; i++)
          childOf('layers.$i')! as SmartTurnEncoderLayer,
      ];

  /// Encodes HF-convention features [inputFeatures] `[B, nMels, nFrames]` into
  /// `[B, nFrames / 2, d]`. Disposes all intermediates; [inputFeatures] stays
  /// the caller's.
  MlxArray call(MlxArray inputFeatures) {
    // (B, n_mels, n_frames) -> channels-last (B, n_frames, n_mels) for Conv1d.
    var h = inputFeatures.transposed(<int>[0, 2, 1]);
    final c1 = _conv1(h);
    h.dispose();
    h = gelu(c1);
    c1.dispose();
    final c2 = _conv2(h);
    h.dispose();
    h = gelu(c2);
    c2.dispose();

    final seqLen = h.shape[1];
    final posIndices = MlxArray.fromInt32(
      Int32List.fromList(<int>[for (var i = 0; i < seqLen; i++) i]),
      <int>[seqLen],
    );
    final pos = _embedPositions(posIndices); // [seqLen, d]
    posIndices.dispose();
    final withPos = add(h, pos);
    h.dispose();
    pos.dispose();
    h = withPos;

    for (final layer in _layers) {
      final next = layer(h);
      h.dispose();
      h = next;
    }
    final out = _layerNorm(h);
    h.dispose();
    return out;
  }
}

/// The Smart Turn v3.2 endpoint classifier.
///
/// Port of `SmartTurnModel` (SmartTurn.swift:154-338). Construct via
/// [SmartTurn.load] (pinned weights) or [fromDirectory] (a local snapshot);
/// construct directly plus [update] only in tests.
class SmartTurnModel extends Module {
  SmartTurnModel(this.config) {
    final d = config.encoderConfig.dModel;
    child('encoder', SmartTurnEncoder(config.encoderConfig));
    // `pool_attention` and `classifier` are `nn.Sequential`s upstream; the
    // checkpoint keys carry their positional indices, which this port (like the
    // Swift) flattens into distinct child names.
    child('pool_attention_0', Linear(d, 256));
    child('pool_attention_2', Linear(256, 1));
    child('classifier_0', Linear(d, 256));
    child('classifier_1', LayerNorm(256));
    child('classifier_4', Linear(256, 64));
    child('classifier_6', Linear(64, 1));
  }

  final SmartTurnConfig config;

  bool _closed = false;

  /// Whether [close] has run.
  bool get isClosed => _closed;

  /// Releases every parameter and drops MLX's buffer cache. Idempotent.
  void close() {
    if (_closed) return;
    _closed = true;
    final owned = Set<MlxArray>.identity()..addAll(parameters().values);
    for (final parameter in owned) {
      parameter.dispose();
    }
    clearCache();
  }

  SmartTurnEncoder get encoder => childOf('encoder')! as SmartTurnEncoder;
  Linear get _poolAttention0 => childOf('pool_attention_0')! as Linear;
  Linear get _poolAttention2 => childOf('pool_attention_2')! as Linear;
  Linear get _classifier0 => childOf('classifier_0')! as Linear;
  LayerNorm get _classifier1 => childOf('classifier_1')! as LayerNorm;
  Linear get _classifier4 => childOf('classifier_4')! as Linear;
  Linear get _classifier6 => childOf('classifier_6')! as Linear;

  /// The compute dtype named by `config.dtype` (`float16` or float32).
  DType get modelDType =>
      config.dtype == 'float16' ? DType.float16 : DType.float32;

  /// The window duration (seconds) the front-end crops/pads to.
  int get maxAudioSeconds => config.processorConfig.maxAudioSeconds;

  /// The sample rate the front-end expects (`SttModel.sampleRate` in spirit;
  /// Smart Turn is not an [SttModel] so there is no interface to implement).
  int get sampleRate => config.processorConfig.samplingRate;

  /// The endpoint decision threshold shipped with the checkpoint.
  double get threshold => config.processorConfig.threshold;

  /// Runs the classifier over encoder features [inputFeatures] `[nMels,
  /// nFrames]` or `[B, nMels, nFrames]`.
  ///
  /// Returns `[B, 1]` sigmoid probabilities, or raw logits when [returnLogits].
  /// Port of `callAsFunction` (SmartTurn.swift:182-204). Does not dispose
  /// [inputFeatures].
  MlxArray call(MlxArray inputFeatures, {bool returnLogits = false}) {
    _ensureOpen();
    final batched = inputFeatures.ndim == 2
        ? inputFeatures.expandedDimensions(0)
        : inputFeatures;
    final typed = batched.dtype == modelDType
        ? batched
        : batched.astype(modelDType);

    final hidden = encoder(typed); // [B, T, d]
    if (!identical(typed, batched)) typed.dispose();
    if (!identical(batched, inputFeatures)) batched.dispose();

    // Attention pooling: softmax over TIME (axis 1) of a 2-layer scorer.
    final scored = _poolAttention0(hidden);
    final activated = tanh(scored);
    scored.dispose();
    final logitsAttn = _poolAttention2(activated); // [B, T, 1]
    activated.dispose();
    final attn = softmax(logitsAttn, axis: 1);
    logitsAttn.dispose();
    final weighted = multiply(hidden, attn);
    hidden.dispose();
    attn.dispose();
    final pooled = sum(weighted, axes: <int>[1]); // [B, d]
    weighted.dispose();

    var x = _classifier0(pooled);
    pooled.dispose();
    final normed = _classifier1(x);
    x.dispose();
    x = gelu(normed);
    normed.dispose();
    final hidden4 = _classifier4(x);
    x.dispose();
    x = gelu(hidden4);
    hidden4.dispose();
    final logits = _classifier6(x); // [B, 1]
    x.dispose();

    if (returnLogits) return logits;
    final probabilities = sigmoid(logits);
    logits.dispose();
    return probabilities;
  }

  /// Scores one window of mono [samples].
  ///
  /// [sampleRate] is the rate of [samples] (null = the model's own
  /// [sampleRate]); the front-end resamples, keeps the TAIL of an over-long
  /// clip, LEFT-pads a short one, and z-normalizes — see
  /// `smart_turn_features.dart`. [threshold] overrides the checkpoint's.
  ///
  /// Port of `predictEndpoint` (SmartTurn.swift:250-260) via the `[Float]`
  /// front door of `SmartTurnModel+Samples.swift`.
  SmartTurnEndpointOutput predictEndpoint(
    Float32List samples, {
    int? sampleRate,
    double? threshold,
  }) {
    _ensureOpen();
    final features = smartTurnInputFeatures(
      samples,
      sampleRate: sampleRate,
      processor: config.processorConfig,
    );
    final probabilities = call(features); // [1, 1]
    features.dispose();
    final f32 = probabilities.dtype == DType.float32
        ? probabilities
        : probabilities.astype(DType.float32);
    if (!identical(f32, probabilities)) probabilities.dispose();
    // `[0, 0]` — the Swift's `self(features)[0, 0].item(Float.self)`.
    final head = f32.sliceAxis(0, begin: 0, end: 1);
    f32.dispose();
    final scalar = head.reshaped(<int>[1]);
    head.dispose();
    final probability = scalar.item();
    scalar.dispose();

    final decisionThreshold = threshold ?? this.threshold;
    return SmartTurnEndpointOutput(
      // Strict `>`: a probability exactly on the threshold leaves the turn open.
      prediction: probability > decisionThreshold ? 1 : 0,
      probability: probability,
    );
  }

  void _ensureOpen() {
    if (_closed) {
      throw StateError('SmartTurnModel is closed.');
    }
  }

  // --- Loading --------------------------------------------------------------

  /// Rewrites one checkpoint key into this port's registered name.
  ///
  /// Port of `SmartTurnModel.remapKey` (SmartTurn.swift:262-275): strip the
  /// `inner.` prefix the exporter puts on the wrapped module, then flatten the
  /// `nn.Sequential` positional dots into `_`-joined child names.
  static String remapKey(String key) {
    var out = key;
    if (out.startsWith('inner.')) {
      out = out.substring('inner.'.length);
    }
    for (final index in const <String>['0', '2']) {
      out = out.replaceAll('pool_attention.$index.', 'pool_attention_$index.');
    }
    for (final index in const <String>['0', '1', '4', '6']) {
      out = out.replaceAll('classifier.$index.', 'classifier_$index.');
    }
    return out;
  }

  /// Funnels raw checkpoint [weights] into this port's registered names.
  ///
  /// Port of `SmartTurnModel.sanitize` (SmartTurn.swift:277-312). Dropped
  /// (`val_*`) arrays and superseded transposition originals are disposed; the
  /// returned arrays are unowned until handed to a strict [update], which takes
  /// ownership.
  ///
  /// The four shape fixups are conditional in the Swift and stay conditional
  /// here — they are guards against an exporter that emits the other
  /// orientation, and are all inert on the pinned `mlx-community/smart-turn-v3`
  /// checkpoint except the two conv transposes.
  static Map<String, MlxArray> sanitize(Map<String, MlxArray> weights) {
    final sanitized = <String, MlxArray>{};
    weights.forEach((String rawKey, MlxArray raw) {
      // Validation-split leftovers in some exports; never part of the model.
      if (rawKey.startsWith('val_')) {
        raw.dispose();
        return;
      }
      final key = remapKey(rawKey);
      var value = raw;

      void replace(MlxArray next) {
        value.dispose();
        value = next;
      }

      if ((key == 'encoder.conv1.weight' || key == 'encoder.conv2.weight') &&
          value.ndim == 3) {
        // PyTorch Conv1d [out, in, kernel] -> MLX Conv1d [out, kernel, in].
        replace(value.transposed(<int>[0, 2, 1]));
      }
      if (key.endsWith('fc1.weight') &&
          value.ndim == 2 &&
          value.shape[0] < value.shape[1]) {
        replace(value.transposed(<int>[1, 0]));
      }
      if (key.endsWith('fc2.weight') &&
          value.ndim == 2 &&
          value.shape[0] > value.shape[1]) {
        replace(value.transposed(<int>[1, 0]));
      }
      if (key == 'pool_attention_0.weight' &&
          value.ndim == 2 &&
          value.shape[0] != 256) {
        replace(value.transposed(<int>[1, 0]));
      }
      if (key == 'pool_attention_2.weight' &&
          value.ndim == 2 &&
          value.shape[0] != 1) {
        replace(value.transposed(<int>[1, 0]));
      }

      final superseded = sanitized[key];
      if (superseded != null) superseded.dispose();
      sanitized[key] = value;
    });
    return sanitized;
  }

  /// Merges every `*.safetensors` shard in [dir] and sanitizes it.
  ///
  /// The returned arrays are unowned until handed to a strict [update].
  static Map<String, MlxArray> loadSanitizedWeights(Directory dir) {
    final shards = dir
        .listSync()
        .whereType<File>()
        .where((File f) => f.path.endsWith('.safetensors'))
        .toList()
      ..sort((File a, File b) => a.path.compareTo(b.path));
    if (shards.isEmpty) {
      throw UnsupportedError(
        'No .safetensors weights found in ${dir.path}. Smart Turn loads '
        'safetensors only (as the Swift does); point at a converted '
        '${kSmartTurnWeights.repoId} snapshot.',
      );
    }
    final weights = <String, MlxArray>{};
    for (final shard in shards) {
      weights.addAll(loadSafetensors(shard.path));
    }
    return sanitize(weights);
  }

  /// Loads a Smart Turn model from a local snapshot [dir] (`config.json` +
  /// one or more `*.safetensors`).
  ///
  /// Port of `fromModelDirectory` (SmartTurn.swift:314-337), including its
  /// `verify: .noUnusedKeys` — here the strict [update], which also reports
  /// missing keys.
  static SmartTurnModel fromDirectory(Directory dir) {
    final configText = File('${dir.path}/config.json').readAsStringSync();
    final config = SmartTurnConfig.parse(configText);
    final model = SmartTurnModel(config);
    model.update(loadSanitizedWeights(dir), strict: true);
    eval(model.parameters().values.toList(growable: false));
    return model;
  }
}

/// Entry point for loading the Smart Turn v3.2 endpoint classifier.
///
/// Port of `SmartTurnScorer.loadPinned` + `SmartTurnModel.loadPinned`
/// (SmartTurnDetector.swift / SmartTurnModel+Samples.swift), minus the actor:
/// Dart callers get isolation from a worker isolate instead (see
/// `package:speech_mlx`'s `MlxSmartTurnScorer`).
abstract final class SmartTurn {
  /// Resolves the PINNED weights (downloading and SHA256-verifying them on a
  /// cold cache), caps MLX's buffer cache, loads the model, and warms it up.
  ///
  /// Unlike `STT.loadModel` there is no repo argument: the revision and the
  /// per-file hashes in [kSmartTurnWeights] are the contract (ectos
  /// `docs/upgrades.md` axis P). [modelDirectory] bypasses the hub entirely for
  /// an already-materialized snapshot — the seam the parity harness and the
  /// weights tests use.
  ///
  /// - [gpuCacheLimitBytes]: the MLX buffer-cache ceiling
  ///   ([kSmartTurnGpuCacheLimitBytes]); pass null to leave it untouched.
  /// - [warmup]: score 1 s of silence before returning so the first live window
  ///   does not pay Metal kernel JIT. Costs ~2 s.
  static Future<SmartTurnModel> load({
    Directory? modelDirectory,
    String? hfToken,
    void Function(HubProgress)? onProgress,
    Directory? cacheRoot,
    int? gpuCacheLimitBytes = kSmartTurnGpuCacheLimitBytes,
    bool warmup = true,
  }) async {
    final dir = modelDirectory ??
        await resolveOrDownloadModel(
          kSmartTurnWeights.repoId,
          revision: kSmartTurnWeights.revision,
          pinned: kSmartTurnWeights.files,
          hfToken: hfToken,
          onProgress: onProgress,
          cacheRoot: cacheRoot,
        );

    // Set the ceiling BEFORE the first allocation, as the Swift does.
    if (gpuCacheLimitBytes != null) setCacheLimit(gpuCacheLimitBytes);

    final model = SmartTurnModel.fromDirectory(dir);
    if (warmup) {
      final silence = Float32List(
        (kSmartTurnWarmupSeconds * model.sampleRate).round(),
      );
      model.predictEndpoint(silence);
    }
    return model;
  }
}
