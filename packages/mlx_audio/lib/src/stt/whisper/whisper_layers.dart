/// Whisper encoder/decoder layers with KV cache — port of `WhisperLayers.swift`.
///
/// Structure and op order follow the Swift 1:1; the numerics match
/// `mlx_whisper.whisper.{AudioEncoder,TextDecoder,ResidualAttentionBlock,
/// MultiHeadAttention}` (the reference both ports share), so the fixture goldens
/// generated from mlx-whisper pass here.
///
/// Registered parameter names equal the HF-layout checkpoint keys — the sanitize
/// funnel in `whisper_model.dart` rewrites BOTH the HF and the mlx-whisper
/// checkpoint layouts into these names:
///   `q_proj`/`k_proj`/`v_proj`/`out_proj` (attention; k_proj has NO bias),
///   `self_attn`/`self_attn_layer_norm`, `encoder_attn`/`encoder_attn_layer_norm`,
///   `fc1`/`fc2`/`final_layer_norm`, `conv1`/`conv2`, `embed_positions`,
///   `embed_tokens`, `layer_norm`, `layers.N`.
///
/// Every intermediate MLX array is disposed eagerly. Per-layer KV caches
/// ([WhisperLayerCache]) grow the self-attn keys/values by concatenation each
/// step (disposing the superseded pair) and compute the cross-attn keys/values
/// exactly once per chunk (reused for every subsequent step).
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import 'whisper_config.dart';

// --- Attention --------------------------------------------------------------

/// Multi-head attention shared by encoder self-attention and decoder
/// self/cross-attention. Whisper omits the bias on `k_proj`; all other
/// projections carry bias. Scaling is `headDim^-0.5`.
class WhisperAttention extends Module {
  WhisperAttention({
    required this.embedDim,
    required this.numHeads,
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  })  : headDim = embedDim ~/ numHeads,
        scaling = math.pow(embedDim ~/ numHeads, -0.5).toDouble() {
    child('q_proj', quant.makeLinear('$path.q_proj', embedDim, embedDim));
    child('k_proj',
        quant.makeLinear('$path.k_proj', embedDim, embedDim, bias: false));
    child('v_proj', quant.makeLinear('$path.v_proj', embedDim, embedDim));
    child('out_proj', quant.makeLinear('$path.out_proj', embedDim, embedDim));
  }

  final int embedDim;
  final int numHeads;
  final int headDim;
  final double scaling;

  LinearLike get qProj => childOf('q_proj')! as LinearLike;
  LinearLike get kProj => childOf('k_proj')! as LinearLike;
  LinearLike get vProj => childOf('v_proj')! as LinearLike;
  LinearLike get outProj => childOf('out_proj')! as LinearLike;

  /// Runs attention with optional cached K/V (the decoder's autoregressive
  /// path). Returns `(output, keys, values)` — the caller owns all three and,
  /// for the decoder, stores keys/values into the per-layer cache.
  ///
  /// When [cachedKeys]/[cachedValues] are supplied, the freshly projected K/V of
  /// [keyValueInput] are concatenated onto them along the sequence axis (axis 2
  /// of `[B, H, T, hd]`); otherwise K/V are projected from [keyValueInput]
  /// directly. [mask] is passed to the fused SDPA as an additive array (null =
  /// no mask).
  (MlxArray, MlxArray, MlxArray) call(
    MlxArray hidden, {
    required MlxArray keyValueInput,
    MlxArray? cachedKeys,
    MlxArray? cachedValues,
    MlxArray? mask,
  }) {
    final b = hidden.shape[0];
    final tq = hidden.shape[1];

    final q = _toHeads(qProj(hidden), b, tq);

    final MlxArray keys;
    final MlxArray values;
    if (cachedKeys != null && cachedValues != null) {
      final tNew = keyValueInput.shape[1];
      final kProjOut = kProj(keyValueInput);
      final newK = _toHeads(kProjOut, b, tNew);
      final vProjOut = vProj(keyValueInput);
      final newV = _toHeads(vProjOut, b, tNew);
      keys = concatenated(<MlxArray>[cachedKeys, newK], axis: 2);
      values = concatenated(<MlxArray>[cachedValues, newV], axis: 2);
      newK.dispose();
      newV.dispose();
    } else {
      final tk = keyValueInput.shape[1];
      keys = _toHeads(kProj(keyValueInput), b, tk);
      values = _toHeads(vProj(keyValueInput), b, tk);
    }

    final attn = scaledDotProductAttention(q, keys, values,
        scale: scaling, mask: mask);
    q.dispose();
    final out = outProj(_fromHeads(attn, b, tq));
    attn.dispose();
    return (out, keys, values);
  }

  /// `[B, T, embedDim]` projection -> `[B, numHeads, T, headDim]`. Disposes
  /// [projected] (it is always a fresh projection owned here).
  MlxArray _toHeads(MlxArray projected, int b, int t) {
    final reshaped = projected.reshaped(<int>[b, t, numHeads, headDim]);
    projected.dispose();
    final heads = reshaped.transposed(<int>[0, 2, 1, 3]);
    reshaped.dispose();
    return heads;
  }

  /// `[B, numHeads, T, headDim]` attention -> `[B, T, embedDim]`.
  MlxArray _fromHeads(MlxArray attn, int b, int tq) {
    final t = attn.transposed(<int>[0, 2, 1, 3]);
    final merged = t.reshaped(<int>[b, tq, embedDim]);
    t.dispose();
    return merged;
  }
}

// --- Encoder ----------------------------------------------------------------

/// One pre-norm encoder block: self-attn (self_attn_layer_norm → attn → res)
/// then FFN (final_layer_norm → fc2(gelu(fc1)) → res).
class WhisperEncoderLayer extends Module {
  WhisperEncoderLayer(
    WhisperConfig config, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) {
    child(
      'self_attn',
      WhisperAttention(
        embedDim: config.dModel,
        numHeads: config.encoderAttentionHeads,
        quant: quant,
        path: '$path.self_attn',
      ),
    );
    child('self_attn_layer_norm', LayerNorm(config.dModel));
    child('fc1',
        quant.makeLinear('$path.fc1', config.dModel, config.encoderFfnDim));
    child('fc2',
        quant.makeLinear('$path.fc2', config.encoderFfnDim, config.dModel));
    child('final_layer_norm', LayerNorm(config.dModel));
  }

  WhisperAttention get _selfAttn => childOf('self_attn')! as WhisperAttention;
  LayerNorm get _selfAttnLayerNorm =>
      childOf('self_attn_layer_norm')! as LayerNorm;
  LinearLike get _fc1 => childOf('fc1')! as LinearLike;
  LinearLike get _fc2 => childOf('fc2')! as LinearLike;
  LayerNorm get _finalLayerNorm => childOf('final_layer_norm')! as LayerNorm;

  /// Runs the block over [x] `[B, T, d]`. Does not dispose [x] (the caller owns
  /// it); returns a fresh `[B, T, d]`.
  MlxArray call(MlxArray x) {
    final normed = _selfAttnLayerNorm(x);
    final (attnOut, k, v) = _selfAttn(normed, keyValueInput: normed);
    normed.dispose();
    k.dispose(); // encoder self-attn keeps no cache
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

/// Whisper audio encoder: conv1 → gelu → conv2 (stride 2) → gelu → + learned
/// positional embedding → pre-norm blocks → final `layer_norm`. A 3000-frame mel
/// window becomes 1500 positions (the fixture: 120 → 60).
class WhisperEncoder extends Module {
  WhisperEncoder(
    WhisperConfig config, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) : _config = config {
    final d = config.dModel;
    child(
      'conv1',
      Conv1d(config.numMelBins, d, 3, stride: 1, padding: 1),
    );
    child('conv2', Conv1d(d, d, 3, stride: 2, padding: 1));
    child('embed_positions',
        quant.makeEmbedding('$path.embed_positions', config.maxSourcePositions, d));
    children('layers', <WhisperEncoderLayer>[
      for (var i = 0; i < config.encoderLayers; i++)
        WhisperEncoderLayer(config, quant: quant, path: '$path.layers.$i'),
    ]);
    child('layer_norm', LayerNorm(d));
  }

  final WhisperConfig _config;

  Conv1d get _conv1 => childOf('conv1')! as Conv1d;
  Conv1d get _conv2 => childOf('conv2')! as Conv1d;
  EmbeddingLike get embedPositions =>
      childOf('embed_positions')! as EmbeddingLike;
  LayerNorm get _layerNorm => childOf('layer_norm')! as LayerNorm;

  List<WhisperEncoderLayer> get _layers => <WhisperEncoderLayer>[
        for (var i = 0; i < _config.encoderLayers; i++)
          childOf('layers.$i')! as WhisperEncoderLayer,
      ];

  /// Encodes mel features [inputFeatures] `[1, nFrames, nMels]` into
  /// `[1, nFrames/2, d]`. Disposes all intermediates; [inputFeatures] is the
  /// caller's.
  MlxArray call(MlxArray inputFeatures) {
    final c1 = _conv1(inputFeatures);
    var h = gelu(c1);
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
    final pos = embedPositions(posIndices); // [seqLen, d]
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

// --- Decoder ----------------------------------------------------------------

/// Per-layer KV cache: self-attn keys/values grow with each new token (the
/// superseded pair is disposed on growth); cross-attn keys/values are computed
/// once per chunk and reused for every subsequent step.
class WhisperLayerCache {
  MlxArray? selfKeys;
  MlxArray? selfValues;
  MlxArray? crossKeys;
  MlxArray? crossValues;

  /// Releases every held array. Call once per chunk when generation ends.
  void dispose() {
    selfKeys?.dispose();
    selfValues?.dispose();
    crossKeys?.dispose();
    crossValues?.dispose();
    selfKeys = null;
    selfValues = null;
    crossKeys = null;
    crossValues = null;
  }
}

/// One pre-norm decoder block: masked self-attn (+ growing cache) → cross-attn
/// (encoder K/V computed once, then reused) → FFN.
class WhisperDecoderLayer extends Module {
  WhisperDecoderLayer(
    WhisperConfig config, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) {
    final d = config.dModel;
    child(
      'self_attn',
      WhisperAttention(
        embedDim: d,
        numHeads: config.decoderAttentionHeads,
        quant: quant,
        path: '$path.self_attn',
      ),
    );
    child('self_attn_layer_norm', LayerNorm(d));
    child(
      'encoder_attn',
      WhisperAttention(
        embedDim: d,
        numHeads: config.decoderAttentionHeads,
        quant: quant,
        path: '$path.encoder_attn',
      ),
    );
    child('encoder_attn_layer_norm', LayerNorm(d));
    child('fc1', quant.makeLinear('$path.fc1', d, config.decoderFfnDim));
    child('fc2', quant.makeLinear('$path.fc2', config.decoderFfnDim, d));
    child('final_layer_norm', LayerNorm(d));
  }

  WhisperAttention get _selfAttn => childOf('self_attn')! as WhisperAttention;
  LayerNorm get _selfAttnLayerNorm =>
      childOf('self_attn_layer_norm')! as LayerNorm;
  WhisperAttention get _encoderAttn =>
      childOf('encoder_attn')! as WhisperAttention;
  LayerNorm get _encoderAttnLayerNorm =>
      childOf('encoder_attn_layer_norm')! as LayerNorm;
  LinearLike get _fc1 => childOf('fc1')! as LinearLike;
  LinearLike get _fc2 => childOf('fc2')! as LinearLike;
  LayerNorm get _finalLayerNorm => childOf('final_layer_norm')! as LayerNorm;

  /// Runs the block over [x] `[1, Tnew, d]`. Mutates [cache] in place (self K/V
  /// grow; cross K/V set once). [selfMask] is the explicit causal array for a
  /// multi-token prefill and null for a single step. Does not dispose [x];
  /// returns a fresh `[1, Tnew, d]`.
  MlxArray call(
    MlxArray x, {
    required MlxArray encoderHidden,
    required MlxArray? selfMask,
    required WhisperLayerCache cache,
  }) {
    // --- self-attention (causal, cached) ---
    final normed = _selfAttnLayerNorm(x);
    final (selfOut, newSelfK, newSelfV) = _selfAttn(
      normed,
      keyValueInput: normed,
      cachedKeys: cache.selfKeys,
      cachedValues: cache.selfValues,
      mask: selfMask,
    );
    normed.dispose();
    final oldSelfK = cache.selfKeys;
    final oldSelfV = cache.selfValues;
    cache.selfKeys = newSelfK;
    cache.selfValues = newSelfV;
    oldSelfK?.dispose();
    oldSelfV?.dispose();
    final h1 = add(x, selfOut);
    selfOut.dispose();

    // --- cross-attention (encoder K/V computed once, then reused) ---
    final crossNormed = _encoderAttnLayerNorm(h1);
    final MlxArray crossOut;
    final cachedCrossK = cache.crossKeys;
    final cachedCrossV = cache.crossValues;
    if (cachedCrossK != null && cachedCrossV != null) {
      // Skip the k/v projection entirely: only q + SDPA + out_proj.
      final attnEnc = _encoderAttn;
      final b = crossNormed.shape[0];
      final tq = crossNormed.shape[1];
      final q = attnEnc._toHeads(attnEnc.qProj(crossNormed), b, tq);
      final attn = scaledDotProductAttention(
        q,
        cachedCrossK,
        cachedCrossV,
        scale: attnEnc.scaling,
        mask: null,
      );
      q.dispose();
      crossOut = attnEnc.outProj(attnEnc._fromHeads(attn, b, tq));
      attn.dispose();
    } else {
      final (out, crossK, crossV) = _encoderAttn(
        crossNormed,
        keyValueInput: encoderHidden,
        mask: null,
      );
      cache.crossKeys = crossK;
      cache.crossValues = crossV;
      crossOut = out;
    }
    crossNormed.dispose();
    final h2 = add(h1, crossOut);
    h1.dispose();
    crossOut.dispose();

    // --- feed-forward ---
    final ffNormed = _finalLayerNorm(h2);
    final a = _fc1(ffNormed);
    ffNormed.dispose();
    final g = gelu(a);
    a.dispose();
    final f = _fc2(g);
    g.dispose();
    final out = add(h2, f);
    h2.dispose();
    f.dispose();
    return out;
  }
}

/// Whisper text decoder: `embed_tokens` + learned `embed_positions` (indexed
/// `[startPosition, start+Tnew)`) → pre-norm blocks → final `layer_norm`.
/// Vocabulary projection is the tied embedding matrix (`projectToVocab`).
class WhisperDecoder extends Module {
  WhisperDecoder(
    WhisperConfig config, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) : _config = config {
    final d = config.dModel;
    child('embed_tokens',
        quant.makeEmbedding('$path.embed_tokens', config.vocabSize, d));
    child('embed_positions',
        quant.makeEmbedding('$path.embed_positions', config.maxTargetPositions, d));
    children('layers', <WhisperDecoderLayer>[
      for (var i = 0; i < config.decoderLayers; i++)
        WhisperDecoderLayer(config, quant: quant, path: '$path.layers.$i'),
    ]);
    child('layer_norm', LayerNorm(d));
  }

  final WhisperConfig _config;

  EmbeddingLike get embedTokens => childOf('embed_tokens')! as EmbeddingLike;
  EmbeddingLike get embedPositions =>
      childOf('embed_positions')! as EmbeddingLike;
  LayerNorm get _layerNorm => childOf('layer_norm')! as LayerNorm;

  List<WhisperDecoderLayer> get _layers => <WhisperDecoderLayer>[
        for (var i = 0; i < _config.decoderLayers; i++)
          childOf('layers.$i')! as WhisperDecoderLayer,
      ];

  /// Runs the decoder for a prefill (multi-token) or a single step. [tokens] is
  /// `[1, Tnew]` (int32); [startPosition] is the position-embedding offset for
  /// the first new token; [caches] holds one [WhisperLayerCache] per layer
  /// (mutated in place). Returns the post-`layer_norm` hidden `[1, Tnew, d]`.
  MlxArray call(
    MlxArray tokens, {
    required int startPosition,
    required MlxArray encoderHidden,
    required List<WhisperLayerCache> caches,
  }) {
    final tNew = tokens.shape[1];
    final posIndices = MlxArray.fromInt32(
      Int32List.fromList(
        <int>[for (var i = 0; i < tNew; i++) startPosition + i],
      ),
      <int>[tNew],
    );
    final posRows = embedPositions(posIndices); // [Tnew, d]
    posIndices.dispose();
    final positions = posRows.expandedDimensions(0); // [1, Tnew, d]
    posRows.dispose();
    final tokEmb = embedTokens(tokens);
    var h = add(tokEmb, positions);
    tokEmb.dispose();
    positions.dispose();

    MlxArray? selfMask;
    if (tNew > 1) {
      selfMask = whisperCausalMask(
        tNew: tNew,
        tTotal: startPosition + tNew,
        dtype: h.dtype,
      );
    }

    final layers = _layers;
    for (var i = 0; i < layers.length; i++) {
      final next = layers[i](
        h,
        encoderHidden: encoderHidden,
        selfMask: selfMask,
        cache: caches[i],
      );
      h.dispose();
      h = next;
    }
    selfMask?.dispose();

    final out = _layerNorm(h);
    h.dispose();
    return out;
  }

  /// Projects hidden states `[..., d]` to vocab logits `[..., vocabSize]` using
  /// the tied embedding matrix (`hidden @ embed_tokens.weight.T`; no `proj_out`).
  ///
  /// When `embed_tokens` was quantized ([QuantizedEmbedding]) the projection
  /// routes through its packed [QuantizedEmbedding.asLinear] (the tied-head path
  /// Q1 built) — never dequantizing the whole [51865, d] table just to project.
  /// Otherwise it is the plain float matmul against the transposed table.
  MlxArray projectToVocab(MlxArray hidden) {
    final emb = embedTokens;
    if (emb is QuantizedEmbedding) return emb.asLinear(hidden);
    final w = emb.paramOf('weight')!; // [vocab, d]
    final wt = w.transposed(<int>[1, 0]); // [d, vocab]
    final out = matmul(hidden, wt);
    wt.dispose();
    return out;
  }
}

/// Explicit additive causal mask `[Tnew, Ttotal]`: `0` where `col <= row +
/// startPos`, else `-1e9`, cast to [dtype]. `startPos = tTotal - tNew`. Built
/// only for a multi-token prefill (`Tnew > 1`); a single step uses no mask.
MlxArray whisperCausalMask({
  required int tNew,
  required int tTotal,
  required DType dtype,
}) {
  final startPosition = tTotal - tNew;
  final rowsData = Int32List.fromList(
    <int>[for (var i = 0; i < tNew; i++) i + startPosition],
  );
  final rows = MlxArray.fromInt32(rowsData, <int>[tNew, 1]);
  final colsData = Int32List.fromList(<int>[for (var i = 0; i < tTotal; i++) i]);
  final cols = MlxArray.fromInt32(colsData, <int>[1, tTotal]);
  final allowed = cols.lessEqual(rows); // [Tnew, Ttotal] bool
  rows.dispose();
  cols.dispose();
  final zero = zeros(<int>[tNew, tTotal], dtype: dtype);
  final negInf = full(<int>[tNew, tTotal], -1e9, dtype: dtype);
  final mask = which(allowed, zero, negInf);
  allowed.dispose();
  zero.dispose();
  negInf.dispose();
  return mask;
}

/// Whisper's fixed sinusoidal position table `[length, channels]`
/// (`WhisperModel.whisperSinusoids`): `logTimescaleIncrement = ln(10000) /
/// (channels/2 - 1)`, the first half of each row is `sin`, the second half
/// `cos`. Used to synthesise the encoder positional embedding when a
/// mlx-whisper checkpoint omits it. [channels] must be even.
MlxArray whisperSinusoids(int length, int channels) {
  if (channels.isOdd) {
    throw ArgumentError('Whisper sinusoid channels must be even, got $channels.');
  }
  final half = channels ~/ 2;
  final logTimescaleIncrement = math.log(10000.0) / math.max(half - 1, 1);
  final values = Float32List(length * channels);
  for (var pos = 0; pos < length; pos++) {
    for (var i = 0; i < half; i++) {
      final scaledTime = pos * math.exp(-logTimescaleIncrement * i);
      values[pos * channels + i] = math.sin(scaledTime);
      values[pos * channels + half + i] = math.cos(scaledTime);
    }
  }
  return MlxArray.fromFloat32(values, <int>[length, channels]);
}
