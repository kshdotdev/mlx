/// PocketTTS FlowLM: the LUT text conditioner + the flow-matching language
/// model (backbone transformer + `SimpleMLPAdaLN` flow net + LSD decode).
///
/// Dart port of python `mlx_audio.tts.models.pocket_tts.flow_lm` +
/// `.conditioners` (mirroring `PocketTTSFlowLM.swift` / `PocketTTSConditioners.swift`).
/// The tokenizer is NOT part of this weight-bearing module (it has no
/// parameters); it lives on the model and feeds token-id arrays in here.
library;

import 'dart:math' as math;

import 'package:mlx/mlx.dart';

import 'pocket_tts_mlp.dart';
import 'pocket_tts_transformer.dart';

/// A batch of token ids `[B, T]` (int32) — python `TokenizedText`.
class TokenizedText {
  const TokenizedText(this.tokens);
  final MlxArray tokens;
}

/// Text conditioner: an embedding LUT with an optional output projection
/// (python `LUTConditioner`). No tokenizer here (it carries no weights).
class LUTConditioner extends Module {
  LUTConditioner({required this.nBins, required this.dim, required this.outputDim}) {
    embed = child('embed', Embedding(nBins + 1, dim));
    if (dim != outputDim) {
      outputProj = child('output_proj', Linear(dim, outputDim, bias: false));
    }
  }

  final int nBins;
  final int dim;
  final int outputDim;
  late final Embedding embed;
  Linear? outputProj;

  MlxArray call(TokenizedText inputs) {
    final embeds = embed(inputs.tokens);
    if (outputProj == null) return embeds;
    final out = outputProj!(embeds);
    embeds.dispose();
    return out;
  }
}

/// Euler-ODE latent-shortcut decode (python `lsd_decode`, default 1 step).
///
/// Draws no randomness: [x0] is the (already-sampled) noise.
MlxArray pocketLsdDecode(
    SimpleMLPAdaLN flowNet, MlxArray condition, MlxArray x0, int numSteps) {
  var current = x0;
  var ownsCurrent = false;
  final batch = x0.shape[0];
  for (var i = 0; i < numSteps; i++) {
    final s = i / numSteps;
    final t = (i + 1) / numSteps;
    final sT = full(<int>[batch, 1], s);
    final tT = full(<int>[batch, 1], t);
    final flowDir = flowNet(condition, sT, tT, current);
    sT.dispose();
    tT.dispose();
    final scaled = flowDir / numSteps;
    flowDir.dispose();
    final next = add(current, scaled);
    scaled.dispose();
    if (ownsCurrent) current.dispose();
    current = next;
    ownsCurrent = true;
  }
  if (!ownsCurrent) return x0.astype(x0.dtype); // numSteps==0 guarded elsewhere
  return current;
}

/// The flow-matching language model (python `FlowLMModel`).
class FlowLMModel extends Module {
  FlowLMModel({
    required LUTConditioner conditioner,
    required SimpleMLPAdaLN flowNet,
    required PocketStreamingTransformer transformer,
    required this.dim,
    required this.ldim,
  }) {
    this.conditioner = child('conditioner', conditioner);
    flowNetModule = child('flow_net', flowNet);
    param('emb_std', ones(<int>[ldim]));
    param('emb_mean', zeros(<int>[ldim]));
    param('bos_emb', zeros(<int>[ldim]));
    inputLinear = child('input_linear', Linear(ldim, dim, bias: false));
    this.transformer = child('transformer', transformer);
    outNorm = child('out_norm', LayerNorm(dim, eps: 1e-5));
    outEos = child('out_eos', Linear(dim, 1));
  }

  final int dim;
  final int ldim;
  late final LUTConditioner conditioner;
  late final SimpleMLPAdaLN flowNetModule;
  late final Linear inputLinear;
  late final PocketStreamingTransformer transformer;
  late final LayerNorm outNorm;
  late final Linear outEos;

  MlxArray get embStd => paramOf('emb_std')!;
  MlxArray get embMean => paramOf('emb_mean')!;
  MlxArray get bosEmb => paramOf('bos_emb')!;

  List<KvCacheSimple> makeCache() => transformer.makeCache();

  MlxArray _backbone(MlxArray input, MlxArray textEmbeddings, int seqLen,
      List<KvCacheSimple> cache) {
    final combined = concatenated(<MlxArray>[textEmbeddings, input], axis: 1);
    final tOut = transformer(combined, cache);
    combined.dispose();
    final normed = outNorm(tOut);
    tOut.dispose();
    if (seqLen == 0) return normed;
    final start = normed.shape[1] - seqLen;
    final sliced = normed.sliceAxis(1, begin: start);
    normed.dispose();
    return sliced;
  }

  /// Runs one FlowLM step. Returns `(nextLatent [B, ldim], isEos [B, 1])`.
  ///
  /// Draws exactly one `randomNormal([B, ldim])` (the noise), in this order:
  /// EOS readback first (no draw), then the noise draw, then the deterministic
  /// LSD decode — matching python `FlowLMModel.__call__` for RNG parity.
  (MlxArray, MlxArray) call({
    required MlxArray sequence,
    required MlxArray textEmbeddings,
    required List<KvCacheSimple> cache,
    required int lsdDecodeSteps,
    required double temperature,
    double? noiseClamp,
    required double eosThreshold,
  }) {
    if (lsdDecodeSteps <= 0) {
      throw ArgumentError('lsd_decode_steps must be > 0 for generation.');
    }
    final bos = bosEmb.reshaped(<int>[1, 1, ldim]);
    final nanMask = sequence.notEqual(sequence);
    final seq = which(nanMask, bos, sequence);
    bos.dispose();
    nanMask.dispose();

    final input = inputLinear(seq);
    final seqLen = seq.shape[1];
    final backboneOut = _backbone(input, textEmbeddings, seqLen, cache);
    input.dispose();
    seq.dispose();
    final transformerOut = backboneOut.astype(DType.float32);
    if (!identical(transformerOut, backboneOut)) backboneOut.dispose();

    final lastToken = _lastToken(transformerOut);
    transformerOut.dispose();

    final eosLogits = outEos(lastToken);
    final isEos = eosLogits.greater(eosThreshold);
    eosLogits.dispose();

    final b = lastToken.shape[0];
    final rawNoise = randomNormal(<int>[b, ldim]);
    final std = math.sqrt(temperature);
    var noise = rawNoise * std;
    rawNoise.dispose();
    if (noiseClamp != null) {
      final clamped = clip(noise, min: -noiseClamp, max: noiseClamp);
      noise.dispose();
      noise = clamped;
    }

    final nextLatent = pocketLsdDecode(flowNetModule, lastToken, noise, lsdDecodeSteps);
    lastToken.dispose();
    noise.dispose();
    return (nextLatent, isEos);
  }

  /// `transformerOut[:, -1]` → `[B, dim]`.
  static MlxArray _lastToken(MlxArray x) {
    final t = x.shape[1];
    final s = x.sliceAxis(1, begin: t - 1, end: t);
    final out = s.squeezed(<int>[1]);
    s.dispose();
    return out;
  }
}
