/// Parakeet Conformer encoder (dw-striding subsampling + Conformer blocks).
///
/// Dart port of `ParakeetConformer.swift`. Structure and op order follow the
/// Swift 1:1; the numerics match parakeet-mlx `conformer.*` (the reference both
/// ports share), so the module goldens generated from parakeet-mlx pass here.
///
/// Registered names equal the checkpoint keys. One structural note: the Swift
/// (and this port) name the subsampling conv stack `conv0` /
/// `depthwise_layers.N` / `pointwise_layers.N`, whereas parakeet-mlx stores it
/// as a flat `conv.{0,2,3,...}` list; the golden generator renames those export
/// keys so the strict `Module.update` here still matches (see
/// `tools/oracle/gen_parakeet_goldens.py`).
///
/// B=1 whole-clip inference only: `rel_pos` attention, `dw_striding`
/// subsampling, no masking, no dropout.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import 'nemo_attention.dart';
import 'parakeet_config.dart';

/// Conformer feed-forward module (ParakeetConformer.swift `ParakeetFeedForward`):
/// `linear2(silu(linear1(x)))`. Keys: `linear1`, `linear2`.
class ConformerFeedForward extends Module {
  ConformerFeedForward(
    int dModel,
    int dFf, {
    bool useBias = true,
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) {
    child('linear1',
        quant.makeLinear('$path.linear1', dModel, dFf, bias: useBias));
    child('linear2',
        quant.makeLinear('$path.linear2', dFf, dModel, bias: useBias));
  }

  MlxArray call(MlxArray x) {
    final h = (childOf('linear1')! as LinearLike)(x);
    final a = silu(h);
    h.dispose();
    final out = (childOf('linear2')! as LinearLike)(a);
    a.dispose();
    return out;
  }
}

/// Conformer convolution module (ParakeetConformer.swift `ParakeetConvolution`):
/// pointwise → GLU gate → depthwise → batch-norm → SiLU → pointwise. Keys:
/// `pointwise_conv1`, `depthwise_conv`, `batch_norm`, `pointwise_conv2`.
///
/// GLU splits `pointwise_conv1(x)` on the channel axis (2) into `a, b` and gates
/// `a * sigmoid(b)`. The depthwise conv carries symmetric `(k-1)/2` padding in
/// its own constructor (Swift form) — numerically identical to parakeet-mlx's
/// explicit `mx.pad` + padding-0 conv.
class ConformerConvolution extends Module {
  ConformerConvolution(EncoderConfig args) {
    final d = args.dModel;
    child(
        'pointwise_conv1',
        Conv1d(d, d * 2, 1, stride: 1, padding: 0, bias: args.useBias));
    child(
        'depthwise_conv',
        Conv1d(d, d, args.convKernelSize,
            stride: 1,
            padding: (args.convKernelSize - 1) ~/ 2,
            groups: d,
            bias: args.useBias));
    child('batch_norm', BatchNorm(d));
    child('pointwise_conv2',
        Conv1d(d, d, 1, stride: 1, padding: 0, bias: args.useBias));
  }

  MlxArray call(MlxArray x) {
    final pw = (childOf('pointwise_conv1')! as Conv1d)(x);
    final parts = split(pw, 2, axis: 2);
    pw.dispose();
    final gate = sigmoid(parts[1]);
    final gated = multiply(parts[0], gate);
    parts[0].dispose();
    parts[1].dispose();
    gate.dispose();
    final dw = (childOf('depthwise_conv')! as Conv1d)(gated);
    gated.dispose();
    final bn = (childOf('batch_norm')! as BatchNorm)(dw);
    dw.dispose();
    final act = silu(bn);
    bn.dispose();
    final out = (childOf('pointwise_conv2')! as Conv1d)(act);
    act.dispose();
    return out;
  }
}

/// One Conformer block (ParakeetConformer.swift `ParakeetConformerBlock`).
///
/// `x = x + 0.5·ff1(norm_ff1(x))`; `x = x + self_attn(norm_self_att(x))`;
/// `x = x + conv(norm_conv(x))`; `x = x + 0.5·ff2(norm_ff2(x))`; `norm_out(x)`.
/// Keys: `norm_feed_forward1`, `feed_forward1`, `norm_self_att`, `self_attn`,
/// `norm_conv`, `conv`, `norm_feed_forward2`, `feed_forward2`, `norm_out`.
class ConformerBlock extends Module {
  ConformerBlock(
    EncoderConfig args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) {
    final d = args.dModel;
    final ffHidden = d * args.ffExpansionFactor;
    child('norm_feed_forward1', LayerNorm(d));
    child(
        'feed_forward1',
        ConformerFeedForward(d, ffHidden,
            useBias: args.useBias, quant: quant, path: '$path.feed_forward1'));
    child('norm_self_att', LayerNorm(d));
    // rel_pos self-attention only (the tdt/parakeet self_attention_model).
    child(
        'self_attn',
        RelPositionMultiHeadAttention(args.nHeads, d,
            bias: args.useBias, quant: quant, path: '$path.self_attn'));
    child('norm_conv', LayerNorm(d));
    child('conv', ConformerConvolution(args));
    child('norm_feed_forward2', LayerNorm(d));
    child(
        'feed_forward2',
        ConformerFeedForward(d, ffHidden,
            useBias: args.useBias, quant: quant, path: '$path.feed_forward2'));
    child('norm_out', LayerNorm(d));
  }

  LayerNorm get _normFf1 => childOf('norm_feed_forward1')! as LayerNorm;
  ConformerFeedForward get _ff1 => childOf('feed_forward1')! as ConformerFeedForward;
  LayerNorm get _normAtt => childOf('norm_self_att')! as LayerNorm;
  RelPositionMultiHeadAttention get _attn =>
      childOf('self_attn')! as RelPositionMultiHeadAttention;
  LayerNorm get _normConv => childOf('norm_conv')! as LayerNorm;
  ConformerConvolution get _conv => childOf('conv')! as ConformerConvolution;
  LayerNorm get _normFf2 => childOf('norm_feed_forward2')! as LayerNorm;
  ConformerFeedForward get _ff2 => childOf('feed_forward2')! as ConformerFeedForward;
  LayerNorm get _normOut => childOf('norm_out')! as LayerNorm;

  MlxArray call(MlxArray x, {required MlxArray posEmb, MlxArray? mask}) {
    // x = x + 0.5 * ff1(norm_ff1(x))
    final n1 = _normFf1(x);
    final f1 = _ff1(n1);
    n1.dispose();
    final f1h = multiply(f1, MlxArray.scalar(0.5));
    f1.dispose();
    var y = add(x, f1h);
    f1h.dispose();

    // x = x + self_attn(norm_self_att(x))
    final xn = _normAtt(y);
    final att = _attn(xn, xn, xn, posEmb: posEmb, mask: mask);
    xn.dispose();
    final y2 = add(y, att);
    y.dispose();
    att.dispose();
    y = y2;

    // x = x + conv(norm_conv(x))
    final nc = _normConv(y);
    final cv = _conv(nc);
    nc.dispose();
    final y3 = add(y, cv);
    y.dispose();
    cv.dispose();
    y = y3;

    // x = x + 0.5 * ff2(norm_ff2(x))
    final n2 = _normFf2(y);
    final f2 = _ff2(n2);
    n2.dispose();
    final f2h = multiply(f2, MlxArray.scalar(0.5));
    f2.dispose();
    final y4 = add(y, f2h);
    y.dispose();
    f2h.dispose();

    final out = _normOut(y4);
    y4.dispose();
    return out;
  }
}

/// Depthwise-striding subsampling front-end (ParakeetConformer.swift
/// `ParakeetDwStridingSubsampling`).
///
/// `expand→conv0→relu→(depthwise→pointwise→relu)*→flatten→out`, halving both the
/// time and frequency axes `log2(subsamplingFactor)` times. Keys: `conv0`,
/// `depthwise_layers.N`, `pointwise_layers.N`, `out`. The subsampling convs and
/// the `out` linear always carry bias (they are not gated by `use_bias`,
/// matching the Swift/parakeet-mlx construction).
class ConformerSubsampling extends Module {
  ConformerSubsampling(
    EncoderConfig args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  })  : subsamplingFactor = args.subsamplingFactor,
        samplingNum = (math.log(args.subsamplingFactor) / math.ln2).round(),
        convChannels = args.subsamplingConvChannels {
    const stride = 2;
    const kernelSize = 3;
    const padding = 1;

    var finalFreq = args.featIn;
    for (var i = 0; i < samplingNum; i++) {
      finalFreq = ((finalFreq + 2 * padding - kernelSize) / stride).floor() + 1;
      if (finalFreq < 1) finalFreq = 1;
    }

    child('conv0', Conv2d(1, convChannels, 3, stride: 2, padding: 1));

    final dw = <Conv2d>[];
    final pw = <Conv2d>[];
    for (var i = 0; i < samplingNum - 1; i++) {
      dw.add(Conv2d(convChannels, convChannels, 3,
          stride: 2, padding: 1, groups: convChannels));
      pw.add(Conv2d(convChannels, convChannels, 1,
          stride: 1, padding: 0, groups: 1));
    }
    _depthwise = children('depthwise_layers', dw);
    _pointwise = children('pointwise_layers', pw);
    child('out',
        quant.makeLinear('$path.out', convChannels * finalFreq, args.dModel));
  }

  final int subsamplingFactor;
  final int samplingNum;
  final int convChannels;
  late final List<Conv2d> _depthwise;
  late final List<Conv2d> _pointwise;

  /// Returns `(features [B, T', dModel], outLengths [B] int32)`.
  (MlxArray, MlxArray) call(MlxArray x, MlxArray lengths) {
    const stride = 2;
    const kernelSize = 3;
    const padding = 1;

    var outLengths = lengths.astype(DType.float32);
    for (var i = 0; i < samplingNum; i++) {
      final shifted = add(outLengths,
          MlxArray.scalar((2 * padding - kernelSize).toDouble()));
      final divided = divide(shifted, MlxArray.scalar(stride.toDouble()));
      shifted.dispose();
      final floored = floor(divided);
      divided.dispose();
      final next = add(floored, MlxArray.scalar(1.0));
      floored.dispose();
      outLengths.dispose();
      outLengths = next;
    }
    final intLengths = outLengths.astype(DType.int32);
    outLengths.dispose();

    var y = x.expandedDimensions(3); // [B, T, F, 1]
    final c0 = (childOf('conv0')! as Conv2d)(y);
    y.dispose();
    y = relu(c0);
    c0.dispose();
    for (var i = 0; i < _depthwise.length; i++) {
      final d = _depthwise[i](y);
      y.dispose();
      final p = _pointwise[i](d);
      d.dispose();
      y = relu(p);
      p.dispose();
    }

    final b = y.shape[0];
    final time = y.shape[1];
    final freq = y.shape[2];
    final channels = y.shape[3];
    final t = y.transposed(<int>[0, 1, 3, 2]);
    y.dispose();
    final flat = t.reshaped(<int>[b, time, channels * freq]);
    t.dispose();
    final out = (childOf('out')! as LinearLike)(flat);
    flat.dispose();
    return (out, intLengths);
  }
}

/// The Parakeet Conformer encoder (ParakeetConformer.swift `ParakeetConformer`).
///
/// `pre_encode` (dw-striding subsampling) → rel-pos encoding → `nLayers`
/// Conformer blocks. No trailing norm (the last block's `norm_out` is final).
/// Keys: `pre_encode.*`, `layers.N.*` (the rel-pos table `pos_enc` carries no
/// checkpoint weights). Only the `rel_pos` + `dw_striding` path is implemented.
class ConformerEncoder extends Module {
  ConformerEncoder(
    this.args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = 'encoder',
  }) {
    if (args.selfAttentionModel != 'rel_pos') {
      throw ArgumentError(
        "ConformerEncoder supports self_attention_model 'rel_pos' only "
        "(got '${args.selfAttentionModel}').",
      );
    }
    if (!(args.subsamplingFactor > 1 &&
        args.subsampling == 'dw_striding' &&
        !args.causalDownsampling)) {
      throw ArgumentError(
        'ConformerEncoder supports dw_striding subsampling (factor > 1, '
        'non-causal) only.',
      );
    }

    _posEnc = NemoRelPositionalEncoding(args.dModel,
        maxLen: args.posEmbMaxLen, scaleInput: args.xscaling);
    _preEncode = child('pre_encode',
        ConformerSubsampling(args, quant: quant, path: '$path.pre_encode'));
    _layers = children('layers', <ConformerBlock>[
      for (var i = 0; i < args.nLayers; i++)
        ConformerBlock(args, quant: quant, path: '$path.layers.$i'),
    ]);
  }

  final EncoderConfig args;
  late final NemoRelPositionalEncoding _posEnc;
  late final ConformerSubsampling _preEncode;
  late final List<ConformerBlock> _layers;

  /// Returns `(encoded [B, T', dModel], outLengths [B] int32)`. [lengths]
  /// defaults to the full input time dimension for each batch item.
  (MlxArray, MlxArray) call(MlxArray x, {MlxArray? lengths}) {
    final batch = x.shape[0];
    final ownLengths = lengths == null;
    final inLengths = lengths ??
        MlxArray.fromInt32(
            Int32List.fromList(List<int>.filled(batch, x.shape[1])),
            <int>[batch]);

    final (encoded, outLengths) = _preEncode(x, inLengths);
    if (ownLengths) inLengths.dispose();

    final (scaledH, posEmb) = _posEnc(encoded);
    encoded.dispose();

    var h = scaledH;
    for (final layer in _layers) {
      final next = layer(h, posEmb: posEmb);
      h.dispose();
      h = next;
    }
    posEmb.dispose();
    return (h, outLengths);
  }
}
