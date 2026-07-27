/// PocketTTS model: FlowLM + Mimi codec + the seeded autoregressive generate
/// loop.
///
/// Dart port of python `mlx_audio.tts.models.pocket_tts.pocket_tts.Model`
/// (mirroring `PocketTTSModel.swift`). Loads from a model directory with NO key
/// remap — registered names mirror the checkpoint exactly (`flow_lm.*`,
/// `mimi.*`, `speaker_proj_weight`). The tokenizer is loaded from the same
/// directory's `tokenizer.json`.
///
/// RNG parity: with the same seed applied immediately before [generate], the
/// noise-draw order is: one draw priming the audio prompt, one draw priming the
/// text tokens per chunk, then one draw per generation step — matching python
/// exactly (LSD decode draws nothing at the default 1 step).
///
/// Port-vs-Swift/python divergences (gelu split, per-step EOS readback,
/// framesAfterEos persist-once, word-count split, rune iteration, the omitted
/// `_expand_flow_cache`, tokenizer authority) are consolidated in ONE place for
/// future Swift-sync: `packages/mlx_audio/doc/PORT_NOTES.md`. The two touched
/// here: python's `_generate_audio_stream_short_text` calls
/// `_expand_flow_cache(sequence_length=1000)` before priming — numerically inert
/// (attention reads only `[:offset]`), so this port omits it (the growing
/// [KvCacheSimple] reallocates identically); and `framesAfterEos` is set ONCE
/// from the first chunk and persists across chunks (see [generateAudioStream]).
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../../codecs/mimi/mimi.dart';
import '../../core/generation.dart';
import 'pocket_tts_config.dart';
import 'pocket_tts_flow_lm.dart';
import 'pocket_tts_mlp.dart';
import 'pocket_tts_text.dart';
import 'pocket_tts_tokenizer.dart';
import 'pocket_tts_transformer.dart';

const double kDefaultTemperature = 0.7;
const int kDefaultLsdDecodeSteps = 1;
const double? kDefaultNoiseClamp = null;
const double kDefaultEosThreshold = -4.0;
const String kDefaultVoice = 'alba';

/// Per-generation streaming state: one KV cache per backbone layer.
class PocketTtsState {
  PocketTtsState(this.flowCache);
  final List<KvCacheSimple> flowCache;

  void dispose() {
    for (final c in flowCache) {
      c.dispose();
    }
  }
}

/// The PocketTTS speech-generation model.
class PocketTTSModel extends Module {
  PocketTTSModel._({
    required this.config,
    required this.modelFolder,
    required FlowLMModel flowLm,
    required MimiAdapter mimi,
    required this.tokenizer,
  }) {
    _flowLm = child('flow_lm', flowLm);
    _mimi = child('mimi', mimi);
    param(
      'speaker_proj_weight',
      zeros(<int>[
        config.flowLM.transformer.dModel,
        config.mimi.quantizer.outputDimension,
      ]),
    );
  }

  final PocketTtsConfig config;
  final Directory modelFolder;
  final PocketTtsTokenizer? tokenizer;
  late final FlowLMModel _flowLm;
  late final MimiAdapter _mimi;

  /// Sampling knobs (python `self.temp` etc.), overridable per [generate] call.
  double temp = kDefaultTemperature;
  int lsdDecodeSteps = kDefaultLsdDecodeSteps;
  double? noiseClamp = kDefaultNoiseClamp;
  double eosThreshold = kDefaultEosThreshold;

  FlowLMModel get flowLm => _flowLm;
  MimiAdapter get mimi => _mimi;
  int get sampleRate => config.mimi.sampleRate;

  // --- Construction --------------------------------------------------------

  /// Builds the (unloaded) model graph from [config].
  static PocketTTSModel fromConfig(
    PocketTtsConfig config, {
    required Directory modelFolder,
    PocketTtsTokenizer? tokenizer,
  }) {
    final bb = config.flowLM.transformer;
    final flowNet = SimpleMLPAdaLN(
      inChannels: config.latentDim,
      modelChannels: config.flowLM.flow.dim,
      outChannels: config.latentDim,
      condChannels: bb.dModel,
      numResBlocks: config.flowLM.flow.depth,
      numTimeConds: 2,
    );
    final conditioner = LUTConditioner(
      nBins: config.flowLM.lookupTable.nBins,
      dim: config.flowLM.lookupTable.dim,
      outputDim: bb.dModel,
    );
    final transformer = PocketStreamingTransformer(
      dModel: bb.dModel,
      numHeads: bb.numHeads,
      numLayers: bb.numLayers,
      dimFeedforward: bb.dimFeedforward,
      maxPeriod: bb.maxPeriod,
    );
    final flowLm = FlowLMModel(
      conditioner: conditioner,
      flowNet: flowNet,
      transformer: transformer,
      dim: bb.dModel,
      ldim: config.latentDim,
    );
    final mimi = _buildMimi(config.mimi);
    return PocketTTSModel._(
      config: config,
      modelFolder: modelFolder,
      flowLm: flowLm,
      mimi: mimi,
      tokenizer: tokenizer,
    );
  }

  static MimiAdapter _buildMimi(PocketMimiConfig m) {
    final seanet = SeanetConfig(
      dimension: m.seanet.dimension,
      channels: m.seanet.channels,
      causal: true,
      nfilters: m.seanet.nFilters,
      nresidualLayers: m.seanet.nResidualLayers,
      ratios: m.seanet.ratios,
      ksize: m.seanet.kernelSize,
      residualKsize: m.seanet.residualKernelSize,
      lastKsize: m.seanet.lastKernelSize,
      dilationBase: m.seanet.dilationBase,
      padMode: m.seanet.padMode,
      trueSkip: true,
      compress: m.seanet.compress,
    );
    final transformer = TransformerConfig(
      dModel: m.transformer.dModel,
      numHeads: m.transformer.numHeads,
      numLayers: m.transformer.numLayers,
      causal: true,
      layerScale: m.transformer.layerScale,
      context: m.transformer.context,
      maxPeriod: m.transformer.maxPeriod,
      dimFeedforward: m.transformer.dimFeedforward,
      convLayout: true,
    );
    return MimiAdapter.build(
      seanet: seanet,
      transformer: transformer,
      quantizerDim: m.quantizer.dimension,
      quantizerOutDim: m.quantizer.outputDimension,
      inputDimension: m.transformer.inputDimension,
      outputDimensions: m.transformer.outputDimensions,
      frameRate: m.frameRate,
      sampleRate: m.sampleRate,
      channels: m.channels,
    );
  }

  /// Loads a PocketTTS model from [dir] (`config.json` + `model.safetensors` +
  /// `tokenizer.json`). Strict weight bind (no remap); floats cast to
  /// [computeDtype] (the checkpoint is bf16, computed in fp32).
  static Future<PocketTTSModel> fromDirectory(
    Directory dir, {
    DType computeDtype = DType.float32,
  }) async {
    final configText = await File('${dir.path}/config.json').readAsString();
    final config = PocketTtsConfig.parse(configText);

    PocketTtsTokenizer? tokenizer;
    final tokFile = File('${dir.path}/tokenizer.json');
    if (tokFile.existsSync()) {
      tokenizer = PocketTtsTokenizer.fromJsonString(
        await tokFile.readAsString(),
      );
    }

    final model = PocketTTSModel.fromConfig(
      config,
      modelFolder: dir,
      tokenizer: tokenizer,
    );

    final weightsFile = File('${dir.path}/model.safetensors');
    if (!weightsFile.existsSync()) {
      throw StateError('model.safetensors not found at ${weightsFile.path}');
    }
    final weights = loadSafetensors(weightsFile.path);
    model.update(weights, strict: true);

    // Cast float params to computeDtype (the checkpoint is bf16; compute in
    // fp32). Only the superseded (re-cast) source arrays are disposed — params
    // that need no cast keep aliasing their loaded array, so those must survive.
    final casted = <String, MlxArray>{};
    final superseded = <MlxArray>[];
    model.parameters().forEach((key, value) {
      if (_isFloat(value.dtype) && value.dtype != computeDtype) {
        casted[key] = value.astype(computeDtype);
        superseded.add(value);
      } else {
        casted[key] = value;
      }
    });
    model.update(casted, strict: true);
    eval(model.parameters().values.toList());
    for (final w in superseded) {
      w.dispose();
    }
    return model;
  }

  static bool _isFloat(DType d) =>
      d == DType.float16 ||
      d == DType.float32 ||
      d == DType.float64 ||
      d == DType.bfloat16;

  // --- Voice loading -------------------------------------------------------

  /// Loads a predefined voice's `audio_prompt` embedding `[1, T, dim]` from
  /// `<modelFolder>/embeddings/<voice>.safetensors`, or null if absent.
  MlxArray? loadPredefinedVoice(String voiceName) {
    final f = File('${modelFolder.path}/embeddings/$voiceName.safetensors');
    if (!f.existsSync()) return null;
    final arrays = loadSafetensors(f.path);
    final prompt = arrays['audio_prompt'];
    for (final e in arrays.entries) {
      if (!identical(e.value, prompt)) e.value.dispose();
    }
    if (prompt == null) return null;
    final f32 = prompt.astype(DType.float32);
    if (!identical(f32, prompt)) prompt.dispose();
    return f32;
  }

  // --- State + cache -------------------------------------------------------

  PocketTtsState initState() => PocketTtsState(_flowLm.makeCache());

  /// Runs one FlowLM step, defaulting any omitted input to its empty tensor.
  /// Returns `(out [B, 1, ldim], isEos [B, 1])`. Port of python
  /// `_run_flow_lm_and_increment_step`.
  (MlxArray, MlxArray) runFlowLM(
    PocketTtsState state, {
    MlxArray? textTokens,
    MlxArray? backboneInputLatents,
    MlxArray? audioConditioning,
  }) {
    final tokens = textTokens ?? zeros(<int>[1, 0], dtype: DType.int32);
    final backbone = backboneInputLatents ?? zeros(<int>[1, 0, _flowLm.ldim]);
    final conditioning = audioConditioning ?? zeros(<int>[1, 0, _flowLm.dim]);

    final textEmb = _flowLm.conditioner(TokenizedText(tokens));
    if (textTokens == null) tokens.dispose();
    final combined = concatenated(<MlxArray>[textEmb, conditioning], axis: 1);
    textEmb.dispose();
    if (audioConditioning == null) conditioning.dispose();

    final (out, isEos) = _flowLm.call(
      sequence: backbone,
      textEmbeddings: combined,
      cache: state.flowCache,
      lsdDecodeSteps: lsdDecodeSteps,
      temperature: temp,
      noiseClamp: noiseClamp,
      eosThreshold: eosThreshold,
    );
    combined.dispose();
    if (backboneInputLatents == null) backbone.dispose();

    final outExpanded = out.expandedDimensions(1);
    out.dispose();
    return (outExpanded, isEos);
  }

  /// Primes the flow cache with an audio-prompt embedding `[1, T, dim]` and
  /// truncates the cache to `T` frames. Port of python
  /// `get_state_for_audio_prompt` (embedding branch).
  PocketTtsState getStateForAudioPrompt(MlxArray conditioning) {
    final state = initState();
    final (out, isEos) = runFlowLM(state, audioConditioning: conditioning);
    out.dispose();
    isEos.dispose();
    sliceFlowCache(state, conditioning.shape[1]);
    return state;
  }

  /// Truncates every flow cache to [numFrames] frames (python
  /// `_slice_flow_cache`: slices the raw `keys`/`values` buffers directly).
  void sliceFlowCache(PocketTtsState state, int numFrames) {
    final target = numFrames < 0 ? 0 : numFrames;
    for (final cache in state.flowCache) {
      final k = cache.keys;
      final v = cache.values;
      if (k == null || v == null) continue;
      final end = target < k.shape[2] ? target : k.shape[2];
      final sk = k.sliceAxis(2, begin: 0, end: end);
      final sv = v.sliceAxis(2, begin: 0, end: end);
      cache.keys = sk;
      cache.values = sv;
      k.dispose();
      v.dispose();
      cache.offset = cache.offset < end ? cache.offset : end;
    }
  }

  int getFlowCacheNumFrames(PocketTtsState state) {
    for (final cache in state.flowCache) {
      final k = cache.keys;
      if (k == null) continue;
      return cache.offset < k.shape[2] ? cache.offset : k.shape[2];
    }
    return 0;
  }

  // --- Decode --------------------------------------------------------------

  /// Denormalizes a raw latent `[1, 1, ldim]`, quantizes, and streams one
  /// Mimi decode step → audio `[1, 1, samples]`.
  MlxArray decodeLatentToAudio(MlxArray nextLatentExpanded) {
    final scaled = multiply(nextLatentExpanded, _flowLm.embStd);
    final dec = add(scaled, _flowLm.embMean);
    scaled.dispose();
    final decT = dec.transposed(<int>[0, 2, 1]);
    dec.dispose();
    final quant = _mimi.quantizer(decT);
    decT.dispose();
    final audio = _mimi.decodeStep(quant);
    quant.dispose();
    return audio;
  }

  // --- Generate ------------------------------------------------------------

  /// Full text→audio generation (port of python `generate`, non-stream path).
  ///
  /// Seed the global RNG immediately before calling this for parity. [maxFrames]
  /// caps generation length per chunk (in addition to the word-count cap).
  MlxArray generate(
    String text, {
    String? voice,
    double? temperature,
    int? maxFrames,
    List<MlxArray>? collectLatents,
    GenerationCancellationToken? cancellationToken,
    void Function(MlxArray chunk, int frameIndex)? onAudioChunk,
  }) {
    cancellationToken?.throwIfCancelled();
    final voiceName = (voice ?? kDefaultVoice).toLowerCase();
    final prompt = loadPredefinedVoice(voiceName);
    if (prompt == null) {
      throw StateError('Missing audio prompt for voice: $voiceName');
    }
    final state = getStateForAudioPrompt(prompt);
    prompt.dispose();

    final prevTemp = temp;
    if (temperature != null) temp = temperature;
    try {
      return generateAudio(
        state,
        text,
        maxFrames: maxFrames,
        collectLatents: collectLatents,
        cancellationToken: cancellationToken,
        onAudioChunk: onAudioChunk,
      );
    } finally {
      temp = prevTemp;
      state.dispose();
    }
  }

  /// Concatenates the per-step audio chunks into one waveform `[samples]`.
  MlxArray generateAudio(
    PocketTtsState state,
    String text, {
    int? framesAfterEos,
    int? maxFrames,
    List<MlxArray>? collectLatents,
    GenerationCancellationToken? cancellationToken,
    void Function(MlxArray chunk, int frameIndex)? onAudioChunk,
  }) {
    final chunks = generateAudioStream(
      state,
      text,
      framesAfterEos: framesAfterEos,
      maxFrames: maxFrames,
      collectLatents: collectLatents,
      cancellationToken: cancellationToken,
      onAudioChunk: onAudioChunk,
    );
    if (chunks.isEmpty) return zeros(<int>[0]);
    if (chunks.length == 1) return chunks[0];
    final out = concatenated(chunks, axis: 0);
    for (final c in chunks) {
      c.dispose();
    }
    return out;
  }

  /// Generates each sentence chunk and returns the concatenated per-step
  /// audio chunks (1-D `[samples]` each). Port of python `generate_audio_stream`.
  List<MlxArray> generateAudioStream(
    PocketTtsState state,
    String text, {
    int? framesAfterEos,
    int? maxFrames,
    List<MlxArray>? collectLatents,
    GenerationCancellationToken? cancellationToken,
    void Function(MlxArray chunk, int frameIndex)? onAudioChunk,
  }) {
    final tok = tokenizer;
    if (tok == null) {
      throw StateError('generateAudioStream requires a tokenizer');
    }
    final promptNumFrames = getFlowCacheNumFrames(state);
    final chunks = splitIntoBestSentences(tok, text);
    final outputs = <MlxArray>[];
    var emittedFrames = 0;
    var framesLocal =
        framesAfterEos; // python: set once, persists across chunks
    try {
      for (final chunk in chunks) {
        cancellationToken?.throwIfCancelled();
        sliceFlowCache(state, promptNumFrames);
        final (_, guess) = prepareTextPrompt(chunk);
        framesLocal ??= guess + 2;
        outputs.addAll(
          _generateAudioStreamShortText(
            state,
            chunk,
            framesLocal,
            maxFrames,
            collectLatents,
            cancellationToken: cancellationToken,
            onAudioChunk: (audio, _) {
              onAudioChunk?.call(audio, emittedFrames);
              emittedFrames++;
            },
          ),
        );
      }
      return outputs;
    } catch (_) {
      for (final output in outputs) {
        output.dispose();
      }
      rethrow;
    }
  }

  List<MlxArray> _generateAudioStreamShortText(
    PocketTtsState state,
    String text,
    int framesAfterEos,
    int? maxFrames,
    List<MlxArray>? collectLatents, {
    GenerationCancellationToken? cancellationToken,
    void Function(MlxArray chunk, int frameIndex)? onAudioChunk,
  }) {
    final tok = tokenizer!;
    _mimi.resetState();
    // (python `_expand_flow_cache(1000)` is numerically inert; omitted.)

    final words = wordCount(text);
    final genLenSec = words * 1.0 + 2.0;
    final computedMax = (genLenSec * _mimi.frameRate).toInt();
    final maxGenLen = maxFrames == null
        ? computedMax
        : (maxFrames < computedMax ? maxFrames : computedMax);

    final ids = tok.encode(text);
    final tokensArr = MlxArray.fromInt32(Int32List.fromList(ids), <int>[
      1,
      ids.length,
    ]);
    final (primeOut, primeEos) = runFlowLM(state, textTokens: tokensArr);
    tokensArr.dispose();
    primeOut.dispose();
    primeEos.dispose();

    var backboneInput = full(<int>[1, 1, _flowLm.ldim], double.nan);
    int? eosStep;
    final outputs = <MlxArray>[];

    try {
      for (var step = 0; step < maxGenLen; step++) {
        cancellationToken?.throwIfCancelled();
        final (nextLatent, isEos) = runFlowLM(
          state,
          backboneInputLatents: backboneInput,
        );
        final eosI = isEos.astype(DType.int32);
        isEos.dispose();
        final eos = eosI.itemInt() != 0;
        eosI.dispose();
        if (eos && eosStep == null) eosStep = step;
        if (eosStep != null && step >= eosStep + framesAfterEos) {
          nextLatent.dispose();
          break;
        }
        if (collectLatents != null) {
          collectLatents.add(nextLatent.squeezed());
        }
        backboneInput.dispose();
        backboneInput = nextLatent; // feed RAW latent back
        final audio = decodeLatentToAudio(backboneInput);
        final chunk1d = audio.squeezed();
        audio.dispose();
        outputs.add(chunk1d);
        onAudioChunk?.call(chunk1d, step);
      }
      return outputs;
    } catch (_) {
      for (final output in outputs) {
        output.dispose();
      }
      rethrow;
    } finally {
      backboneInput.dispose();
    }
  }
}
