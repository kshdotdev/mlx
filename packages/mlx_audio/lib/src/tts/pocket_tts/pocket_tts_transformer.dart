/// PocketTTS FlowLM backbone transformer.
///
/// Dart port of python `mlx_audio.tts.models.pocket_tts.transformer` +
/// `.rope` (mirroring `PocketTTSTransformer.swift`): a causal streaming
/// multi-head attention with fused `in_proj` (`d→3d`, no bias), manual
/// interleaved RoPE (offset from the KV cache), a custom additive causal mask
/// (`li < ri → -1e9`), pre-LayerNorm blocks with exact GELU, and optional
/// (unused here) LayerScale. Registered names mirror the checkpoint:
/// `layers.i.{self_attn.in_proj, self_attn.out_proj, norm1, norm2, linear1,
/// linear2}`.
library;

import 'dart:math' as math;

import 'package:mlx/mlx.dart';

/// Additive causal mask `[n, offset+n]` (`li < ri → -1e9`, else 0).
/// Port of python `create_additive_causal_mask`.
MlxArray pocketCreateAdditiveCausalMask(int n, {int offset = 0}) {
  final total = offset + n;
  final rinds = arange(0, total, dtype: DType.float32);
  final linds =
      offset > 0 ? arange(offset, total, dtype: DType.float32) : rinds;
  final li = linds.reshaped(<int>[n, 1]);
  final ri = rinds.reshaped(<int>[1, total]);
  final maskBool = li.less(ri);
  li.dispose();
  ri.dispose();
  if (!identical(linds, rinds)) linds.dispose();
  rinds.dispose();
  final maskF = maskBool.astype(DType.float32);
  maskBool.dispose();
  final out = maskF * -1e9;
  maskF.dispose();
  return out;
}

/// Applies interleaved RoPE to [q]/[k] (`[B, T, H, D]`) at absolute position
/// [offset]. Port of python `apply_rope`.
(MlxArray, MlxArray) pocketApplyRope(
    MlxArray q, MlxArray k, int offset, double maxPeriod) {
  final b = q.shape[0];
  final t = q.shape[1];
  final h = q.shape[2];
  final d = q.shape[3];
  assert(d % 2 == 0, 'RoPE requires an even head dimension');
  final half = d ~/ 2;

  final idx = arange(0, half, dtype: DType.float32);
  final freqScale = -math.log(maxPeriod) * 2.0 / d;
  final scaledIdx = idx * freqScale;
  idx.dispose();
  final freqs = exp(scaledIdx); // [half]
  scaledIdx.dispose();

  final ar = arange(0, t, dtype: DType.float32);
  final ts0 = ar + offset.toDouble();
  ar.dispose();
  final ts = ts0.reshaped(<int>[1, t, 1, 1]);
  ts0.dispose();
  final freqs4 = freqs.reshaped(<int>[1, 1, 1, half]);
  freqs.dispose();

  final fts = multiply(freqs4, ts); // [1, t, 1, half]
  freqs4.dispose();
  ts.dispose();
  final rotr = cos(fts);
  final roti = sin(fts);
  fts.dispose();

  final qOut = _rotatePair(q, b, t, h, half, d, rotr, roti);
  final kOut = _rotatePair(k, b, t, h, half, d, rotr, roti);
  rotr.dispose();
  roti.dispose();
  return (qOut, kOut);
}

MlxArray _rotatePair(MlxArray x, int b, int t, int h, int half, int d,
    MlxArray rotr, MlxArray roti) {
  final x5 = x.reshaped(<int>[b, t, h, half, 2]);
  final xrS = x5.sliceAxis(4, begin: 0, end: 1);
  final xiS = x5.sliceAxis(4, begin: 1, end: 2);
  x5.dispose();
  final xr = xrS.squeezed(<int>[4]);
  final xi = xiS.squeezed(<int>[4]);
  xrS.dispose();
  xiS.dispose();

  // xor = xr*rotr - xi*roti ; xoi = xr*roti + xi*rotr
  final a = multiply(xr, rotr);
  final bb = multiply(xi, roti);
  final xor = subtract(a, bb);
  a.dispose();
  bb.dispose();
  final c = multiply(xr, roti);
  final dd = multiply(xi, rotr);
  final xoi = add(c, dd);
  c.dispose();
  dd.dispose();
  xr.dispose();
  xi.dispose();

  final stacked5 = stacked(<MlxArray>[xor, xoi], axis: -1); // [b,t,h,half,2]
  xor.dispose();
  xoi.dispose();
  final out = stacked5.reshaped(<int>[b, t, h, d]);
  stacked5.dispose();
  return out;
}

/// Holds the RoPE base period (mirrors python `RotaryEmbedding`).
class PocketRotaryEmbedding {
  const PocketRotaryEmbedding({this.maxPeriod = 10000.0});
  final double maxPeriod;

  (MlxArray, MlxArray) call(MlxArray q, MlxArray k, int offset) =>
      pocketApplyRope(q, k, offset, maxPeriod);
}

/// Causal streaming multi-head attention (fused `in_proj`, RoPE, KV cache).
class PocketStreamingMultiheadAttention extends Module {
  PocketStreamingMultiheadAttention(
      this.embedDim, this.numHeads, this.rope)
      : headDim = embedDim ~/ numHeads,
        scale = 1.0 / math.sqrt((embedDim ~/ numHeads).toDouble()) {
    assert(embedDim % numHeads == 0, 'embed_dim must be divisible by num_heads');
    inProj = child('in_proj', Linear(embedDim, 3 * embedDim, bias: false));
    outProj = child('out_proj', Linear(embedDim, embedDim, bias: false));
  }

  final int embedDim;
  final int numHeads;
  final int headDim;
  final double scale;
  final PocketRotaryEmbedding rope;
  late final Linear inProj;
  late final Linear outProj;

  MlxArray call(MlxArray query, KvCacheSimple? cache) {
    final b = query.shape[0];
    final t = query.shape[1];

    final projFlat = inProj(query);
    final projected = projFlat.reshaped(<int>[b, t, 3, numHeads, headDim]);
    projFlat.dispose();

    var q = _slot(projected, 0);
    var k = _slot(projected, 1);
    final v0 = _slot(projected, 2);
    projected.dispose();

    final offset = cache?.offset ?? 0;
    final (qR, kR) = rope.call(q, k, offset);
    q.dispose();
    k.dispose();
    q = qR;
    k = kR;

    final qT = q.transposed(<int>[0, 2, 1, 3]);
    final kT = k.transposed(<int>[0, 2, 1, 3]);
    final vT = v0.transposed(<int>[0, 2, 1, 3]);
    q.dispose();
    k.dispose();
    v0.dispose();

    final MlxArray kFull;
    final MlxArray vFull;
    if (cache != null) {
      final (kf, vf) = cache.update(kT, vT);
      kT.dispose();
      vT.dispose();
      kFull = kf;
      vFull = vf;
    } else {
      kFull = kT;
      vFull = vT;
    }

    final mask = pocketCreateAdditiveCausalMask(t, offset: offset);
    final out = scaledDotProductAttention(qT, kFull, vFull,
        scale: scale, mask: mask);
    mask.dispose();
    qT.dispose();
    kFull.dispose();
    vFull.dispose();

    final merged = out.transposed(<int>[0, 2, 1, 3]);
    out.dispose();
    final mergedR = merged.reshaped(<int>[b, t, embedDim]);
    merged.dispose();
    final result = outProj(mergedR);
    mergedR.dispose();
    return result;
  }

  /// Extracts `projected[:, :, slot]` → `[B, T, H, Dh]`.
  static MlxArray _slot(MlxArray projected, int slot) {
    final s = projected.sliceAxis(2, begin: slot, end: slot + 1);
    final out = s.squeezed(<int>[2]);
    s.dispose();
    return out;
  }
}

/// One pre-norm transformer block (attention + gated-free GELU MLP).
class PocketStreamingTransformerLayer extends Module {
  PocketStreamingTransformerLayer(
      int dModel, int numHeads, int dimFeedforward, PocketRotaryEmbedding rope) {
    selfAttn = child(
        'self_attn', PocketStreamingMultiheadAttention(dModel, numHeads, rope));
    norm1 = child('norm1', LayerNorm(dModel, eps: 1e-5));
    norm2 = child('norm2', LayerNorm(dModel, eps: 1e-5));
    linear1 = child('linear1', Linear(dModel, dimFeedforward, bias: false));
    linear2 = child('linear2', Linear(dimFeedforward, dModel, bias: false));
  }

  late final PocketStreamingMultiheadAttention selfAttn;
  late final LayerNorm norm1;
  late final LayerNorm norm2;
  late final Linear linear1;
  late final Linear linear2;

  MlxArray call(MlxArray x, KvCacheSimple? cache) {
    final n1 = norm1(x);
    final attnOut = selfAttn(n1, cache);
    n1.dispose();
    final h = add(x, attnOut);
    attnOut.dispose();

    final n2 = norm2(h);
    final l1 = linear1(n2);
    n2.dispose();
    final g = gelu(l1);
    l1.dispose();
    final ff = linear2(g);
    g.dispose();
    final out = add(h, ff);
    h.dispose();
    ff.dispose();
    return out;
  }
}

/// The stack of [PocketStreamingTransformerLayer]s (shared RoPE).
class PocketStreamingTransformer extends Module {
  PocketStreamingTransformer({
    required this.dModel,
    required this.numHeads,
    required this.numLayers,
    required int dimFeedforward,
    required double maxPeriod,
  }) : rope = PocketRotaryEmbedding(maxPeriod: maxPeriod) {
    layers = children(
      'layers',
      <PocketStreamingTransformerLayer>[
        for (var i = 0; i < numLayers; i++)
          PocketStreamingTransformerLayer(dModel, numHeads, dimFeedforward, rope),
      ],
    );
  }

  final int dModel;
  final int numHeads;
  final int numLayers;
  final PocketRotaryEmbedding rope;
  late final List<PocketStreamingTransformerLayer> layers;

  List<KvCacheSimple> makeCache() =>
      <KvCacheSimple>[for (var i = 0; i < layers.length; i++) KvCacheSimple()];

  /// Runs [x] `[B, T, dModel]` through every layer, threading [cache].
  MlxArray call(MlxArray x, List<KvCacheSimple> cache) {
    var h = x;
    var owns = false;
    for (var i = 0; i < layers.length; i++) {
      final next = layers[i](h, cache[i]);
      if (owns) h.dispose();
      h = next;
      owns = true;
    }
    // Never return the caller's input aliased (numLayers >= 1 in practice).
    if (!owns) return x.astype(x.dtype);
    return h;
  }
}
