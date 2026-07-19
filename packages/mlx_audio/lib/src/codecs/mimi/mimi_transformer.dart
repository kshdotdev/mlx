/// Mimi projected transformer (Dart port of
/// `mlx_audio.codec.models.mimi.modules.transformer`, mirroring the Swift
/// `MLXAudioCodecs/Mimi/Transformer.swift`).
///
/// PocketTTS uses: pre-norm LayerNorm (eps 1e-5), no-gating MLP with the tanh
/// `geluApprox` activation, LayerScale, traditional RoPE (base 10000), a
/// context-window causal mask, and a growing [KvCacheSimple] per layer. The
/// additive mask is built exactly as the oracle (arange positions + context),
/// so masking-out matches trimming the KV to the window.
///
/// Registered names mirror the checkpoint: `transformer.layers.N.{gating.linear1,
/// gating.linear2, norm1, norm2, layer_scale_1, layer_scale_2, self_attn.in_proj,
/// self_attn.out_proj}`, plus optional `input_proj` / `output_projs.N`.
library;

import 'dart:math' as math;

import 'package:mlx/mlx.dart';

/// Transformer dimensions (python `TransformerConfig`). Only the PocketTTS
/// subset is modelled (kv_repeat 1, no conv-block, no cross-attention, gating
/// off, layer_norm).
class TransformerConfig {
  const TransformerConfig({
    required this.dModel,
    required this.numHeads,
    required this.numLayers,
    required this.causal,
    required this.layerScale,
    required this.context,
    required this.maxPeriod,
    required this.dimFeedforward,
    required this.convLayout,
    this.positionalEmbedding = 'rope',
    this.norm = 'layer_norm',
    this.biasFF = false,
    this.biasAttn = false,
    this.kvRepeat = 1,
  });

  final int dModel;
  final int numHeads;
  final int numLayers;
  final bool causal;
  final double? layerScale;
  final int context;
  final double maxPeriod;
  final int dimFeedforward;
  final bool convLayout;
  final String positionalEmbedding;
  final String norm;
  final bool biasFF;
  final bool biasAttn;
  final int kvRepeat;

  int get headDim => dModel ~/ numHeads;
}

/// Identity module (python `Id`); returns a copy so callers may dispose freely.
class Id extends Module {
  MlxArray call(MlxArray xs) => xs + 0;
}

/// Learned per-channel scale (python `LayerScale`).
class LayerScale extends Module {
  LayerScale(int dim) {
    param('scale', ones(<int>[dim]));
  }

  MlxArray call(MlxArray xs) => multiply(xs, paramOf('scale')!);
}

/// Multi-head self-attention with RoPE, a growing KV cache, and a context-window
/// additive causal mask (python `Attention`).
class Attention extends Module {
  Attention(this.cfg) {
    final numKv = cfg.numHeads ~/ cfg.kvRepeat;
    final outDim = cfg.dModel + 2 * numKv * (cfg.dModel ~/ cfg.numHeads);
    inProj = child('in_proj', Linear(cfg.dModel, outDim, bias: cfg.biasAttn));
    outProj = child('out_proj', Linear(cfg.dModel, cfg.dModel, bias: cfg.biasAttn));
    _scale = 1.0 / math.sqrt(cfg.headDim.toDouble());
    _useRope = cfg.positionalEmbedding == 'rope';
  }

  final TransformerConfig cfg;
  late final Linear inProj;
  late final Linear outProj;
  late final double _scale;
  late final bool _useRope;

  MlxArray _part(MlxArray qkv, int idx, int b, int t, int h, int hd) {
    final s = qkv.sliceAxis(2, begin: idx, end: idx + 1); // [b,t,1,H,hd]
    final r = s.reshaped(<int>[b, t, h, hd]);
    s.dispose();
    final tr = r.transposed(<int>[0, 2, 1, 3]); // [b,H,t,hd]
    r.dispose();
    return tr;
  }

  MlxArray call(MlxArray xs, KvCacheSimple cache, {MlxArray? mask}) {
    final b = xs.shape[0];
    final t = xs.shape[1];
    final hd = xs.shape[2];
    final h = cfg.numHeads;
    final headDim = cfg.headDim;

    final offset = cache.offset;

    final proj = inProj(xs);
    final qkv = proj.reshaped(<int>[b, t, 3, h, headDim]);
    proj.dispose();
    var q = _part(qkv, 0, b, t, h, headDim);
    var k = _part(qkv, 1, b, t, h, headDim);
    final v = _part(qkv, 2, b, t, h, headDim);
    qkv.dispose();

    if (_useRope) {
      final qr = rope(q, dims: headDim, traditional: true, base: cfg.maxPeriod, offset: offset);
      q.dispose();
      q = qr;
      final kr = rope(k, dims: headDim, traditional: true, base: cfg.maxPeriod, offset: offset);
      k.dispose();
      k = kr;
    }

    final (kFull, vFull) = cache.update(k, v);
    k.dispose();
    v.dispose();

    final kLen = kFull.shape[2];
    final builtMask = mask ?? _causalMask(t, kLen, offset, cache.offset, xs.dtype);

    final out = scaledDotProductAttention(q, kFull, vFull, scale: _scale, mask: builtMask);
    q.dispose();
    kFull.dispose();
    vFull.dispose();
    if (mask == null) builtMask.dispose();

    final merged = out.transposed(<int>[0, 2, 1, 3]).reshaped(<int>[b, t, hd]);
    out.dispose();
    final result = outProj(merged);
    merged.dispose();
    return result;
  }

  MlxArray _causalMask(int t, int kLen, int offset, int cacheOffsetAfter, DType dtype) {
    final deltaOff = cacheOffsetAfter - kLen;
    final posK = arange(0, kLen);
    final posKShift = posK + deltaOff;
    posK.dispose();
    final posKRow = posKShift.reshaped(<int>[1, kLen]);
    posKShift.dispose();
    final posQ = arange(0, t);
    final posQShift = posQ + offset;
    posQ.dispose();
    final posQCol = posQShift.reshaped(<int>[t, 1]);
    posQShift.dispose();

    final delta = subtract(posQCol, posKRow); // [t, kLen]
    posQCol.dispose();
    final kGe0 = posKRow.greaterEqual(0);
    posKRow.dispose();
    final dGe0 = delta.greaterEqual(0);
    var allowed = kGe0.logicalAnd(dGe0);
    kGe0.dispose();
    dGe0.dispose();
    if (cfg.context != 0) {
      final dLt = delta.less(cfg.context);
      final a2 = allowed.logicalAnd(dLt);
      allowed.dispose();
      dLt.dispose();
      allowed = a2;
    }
    delta.dispose();

    final zero = zeros(<int>[t, kLen], dtype: dtype);
    final negInf = full(<int>[t, kLen], -1e9, dtype: dtype);
    final mask2 = which(allowed, zero, negInf);
    allowed.dispose();
    zero.dispose();
    negInf.dispose();
    final mask = mask2.reshaped(<int>[1, 1, t, kLen]);
    mask2.dispose();
    return mask;
  }
}

/// No-gating feed-forward with the tanh gelu approximation (python
/// `MlpNoGating`). No bias.
class MlpNoGating extends Module {
  MlpNoGating(TransformerConfig cfg) {
    linear1 = child('linear1', Linear(cfg.dModel, cfg.dimFeedforward, bias: cfg.biasFF));
    linear2 = child('linear2', Linear(cfg.dimFeedforward, cfg.dModel, bias: cfg.biasFF));
  }

  late final Linear linear1;
  late final Linear linear2;

  MlxArray call(MlxArray xs) {
    final h = linear1(xs);
    final a = geluApprox(h);
    h.dispose();
    final out = linear2(a);
    a.dispose();
    return out;
  }
}

/// Pre-norm transformer layer (python `TransformerLayer`).
class TransformerLayer extends Module {
  TransformerLayer(TransformerConfig cfg) {
    if (cfg.norm != 'layer_norm') {
      throw ArgumentError('unsupported norm type ${cfg.norm}');
    }
    gating = child('gating', MlpNoGating(cfg));
    norm1 = child('norm1', LayerNorm(cfg.dModel, eps: 1e-5));
    norm2 = child('norm2', LayerNorm(cfg.dModel, eps: 1e-5));
    if (cfg.layerScale != null) {
      layerScale1 = child('layer_scale_1', LayerScale(cfg.dModel));
      layerScale2 = child('layer_scale_2', LayerScale(cfg.dModel));
    } else {
      _id1 = child('layer_scale_1', Id());
      _id2 = child('layer_scale_2', Id());
    }
    selfAttn = child('self_attn', Attention(cfg));
  }

  late final MlpNoGating gating;
  late final LayerNorm norm1;
  late final LayerNorm norm2;
  LayerScale? layerScale1;
  LayerScale? layerScale2;
  Id? _id1;
  Id? _id2;
  late final Attention selfAttn;

  MlxArray _scale1(MlxArray x) => layerScale1 != null ? layerScale1!(x) : _id1!(x);
  MlxArray _scale2(MlxArray x) => layerScale2 != null ? layerScale2!(x) : _id2!(x);

  MlxArray call(MlxArray xs, KvCacheSimple cache, {MlxArray? mask}) {
    final n1 = norm1(xs);
    final a = selfAttn(n1, cache, mask: mask);
    n1.dispose();
    final s1 = _scale1(a);
    a.dispose();
    final x1 = add(xs, s1);
    s1.dispose();

    final n2 = norm2(x1);
    final g = gating(n2);
    n2.dispose();
    final s2 = _scale2(g);
    g.dispose();
    final out = add(x1, s2);
    s2.dispose();
    x1.dispose();
    return out;
  }
}

/// Stack of [TransformerLayer]s (python `Transformer`).
class Transformer extends Module {
  Transformer(this.cfg) {
    layers = children('layers',
        <TransformerLayer>[for (var i = 0; i < cfg.numLayers; i++) TransformerLayer(cfg)]);
  }

  final TransformerConfig cfg;
  late final List<TransformerLayer> layers;

  MlxArray call(MlxArray xs, List<KvCacheSimple> cache, {MlxArray? mask}) {
    var x = xs;
    var owns = false;
    for (var i = 0; i < layers.length; i++) {
      final y = layers[i](x, cache[i], mask: mask);
      if (owns) x.dispose();
      x = y;
      owns = true;
    }
    // Always return an owned array (even for 0 layers, copy the input).
    return owns ? x : xs + 0;
  }

  List<KvCacheSimple> makeCache() =>
      <KvCacheSimple>[for (var i = 0; i < cfg.numLayers; i++) KvCacheSimple()];
}

/// Transformer with optional input/output projections and conv-layout swaps
/// (python `ProjectedTransformer`).
class ProjectedTransformer extends Module {
  ProjectedTransformer(TransformerConfig cfg, int inputDim, List<int> outputDims) {
    convLayout = cfg.convLayout;
    transformer = child('transformer', Transformer(cfg));
    if (inputDim != cfg.dModel) {
      inputProj = child('input_proj', Linear(inputDim, cfg.dModel, bias: false));
    }
    final projs = <Linear?>[];
    for (var i = 0; i < outputDims.length; i++) {
      final od = outputDims[i];
      if (od == cfg.dModel) {
        projs.add(null);
      } else {
        projs.add(child('output_projs.$i', Linear(cfg.dModel, od, bias: false)));
      }
    }
    _outProjs = projs;
  }

  late final bool convLayout;
  late final Transformer transformer;
  Linear? inputProj;
  late final List<Linear?> _outProjs;

  List<KvCacheSimple> makeCache() => transformer.makeCache();

  /// Returns one array per configured output projection.
  List<MlxArray> call(MlxArray xIn, List<KvCacheSimple> cache, {MlxArray? mask}) {
    var xs = xIn;
    var owns = false;
    if (convLayout) {
      xs = xIn.swappedAxes(1, 2); // [B,C,T] -> [B,T,C]
      owns = true;
    }
    if (inputProj != null) {
      final p = inputProj!(xs);
      if (owns) xs.dispose();
      xs = p;
      owns = true;
    }
    final tr = transformer(xs, cache, mask: mask);
    if (owns) xs.dispose();
    xs = tr;

    final outs = <MlxArray>[];
    for (final proj in _outProjs) {
      final projected = proj == null ? xs + 0 : proj(xs);
      if (convLayout) {
        final swapped = projected.swappedAxes(1, 2);
        projected.dispose();
        outs.add(swapped);
      } else {
        outs.add(projected);
      }
    }
    xs.dispose();
    return outs;
  }
}
