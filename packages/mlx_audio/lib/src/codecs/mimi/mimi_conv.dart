/// Mimi streaming convolutions (Dart port of
/// `mlx_audio.codec.models.mimi.modules.conv`, which mirrors the Swift
/// `MLXAudioCodecs/Mimi/Conv.swift`).
///
/// Registered names mirror the checkpoint tree exactly (the goldens depend on
/// it): a `StreamableConv1d` nests `conv`(NormConv1d) → `conv`(MimiConv1d) →
/// `weight`/`bias`; a `StreamableConvTranspose1d` nests `convtr` → `convtr` →
/// `weight`/`bias`.
///
/// The streaming `step` methods carry per-instance state — `prevXs` (conv input
/// tail), `leftPadApplied`, and `prevYs` (transpose overlap-add tail) — so a
/// sequence of `step` calls reproduces the full-sequence `call`. Superseded
/// state buffers are disposed on replacement.
library;

import 'dart:math' as math;

import 'package:mlx/mlx.dart';

/// NCL adapter over channels-last conv1d (python `Conv1d`). Holds `weight`
/// `[Cout, K, Cin/groups]` and optional `bias` `[Cout]` directly.
class MimiConv1d extends Module {
  MimiConv1d(
    int inChannels,
    int outChannels,
    this.ksize, {
    this.stride = 1,
    this.padding = 0,
    this.groups = 1,
    this.dilation = 1,
    bool bias = true,
  }) {
    param('weight', zeros(<int>[outChannels, ksize, inChannels ~/ groups]));
    if (bias) param('bias', zeros(<int>[outChannels]));
  }

  final int ksize;
  final int stride;
  final int padding;
  final int groups;
  final int dilation;

  MlxArray? get bias => paramOf('bias');

  /// `[B, Cin, L] -> [B, Cout, L']`.
  MlxArray call(MlxArray xNCL) {
    final xNLC = xNCL.swappedAxes(1, 2);
    final y = conv1d(xNLC, paramOf('weight')!,
        stride: stride, padding: padding, dilation: dilation, groups: groups);
    xNLC.dispose();
    final b = bias;
    final withBias = b == null ? y : add(y, b);
    if (b != null) y.dispose();
    final out = withBias.swappedAxes(1, 2);
    withBias.dispose();
    return out;
  }
}

/// NCL adapter over channels-last transposed conv1d (python `ConvTranspose1d`).
/// Depthwise (`groups == Cin == Cout`, weight `[C, K, 1]`) uses native grouped
/// transposed conv, matching the oracle's `_expanded_weight`/`_expanded_groups`.
class MimiConvTranspose1d extends Module {
  MimiConvTranspose1d(
    this._inChannels,
    this._outChannels,
    this.ksize, {
    this.stride = 1,
    this.padding = 0,
    this.groups = 1,
    bool bias = true,
  }) {
    param('weight',
        zeros(<int>[_outChannels, ksize, _inChannels ~/ groups]));
    if (bias) param('bias', zeros(<int>[_outChannels]));
  }

  final int _inChannels;
  final int _outChannels;
  final int ksize;
  final int stride;
  final int padding;
  final int groups;

  MlxArray? get bias => paramOf('bias');

  /// The effective weight/groups (python `update_in_place`). Returns whether the
  /// weight is a freshly-allocated array the caller must dispose.
  (MlxArray, int, bool) _expanded() {
    final w = paramOf('weight')!;
    if (groups == _inChannels && groups == _outChannels) {
      final s = w.shape;
      if (s.length == 3 && s[0] == 1 && s[1] == ksize && s[2] == _inChannels) {
        // Legacy depthwise layout (1, k, C) -> (C, k, 1).
        return (w.transposed(<int>[2, 1, 0]), groups, true);
      }
      if (s.length == 3 &&
          s[0] == _outChannels &&
          s[1] == ksize &&
          s[2] == _inChannels) {
        // Legacy expanded layout used with groups = 1.
        return (w, 1, false);
      }
    }
    return (w, groups, false);
  }

  /// `[B, Cin, L] -> [B, Cout, L']`.
  MlxArray call(MlxArray xNCL) {
    final xNLC = xNCL.swappedAxes(1, 2);
    final (w, g, ownsW) = _expanded();
    final y = convTranspose1d(xNLC, w,
        stride: stride, padding: padding, groups: g);
    xNLC.dispose();
    if (ownsW) w.dispose();
    final b = bias;
    final withBias = b == null ? y : add(y, b);
    if (b != null) y.dispose();
    final out = withBias.swappedAxes(1, 2);
    withBias.dispose();
    return out;
  }
}

/// Pass-through wrapper registering the conv under `conv` (python `NormConv1d`).
class NormConv1d extends Module {
  NormConv1d(
    int inChannels,
    int outChannels,
    int ksize, {
    int stride = 1,
    int padding = 0,
    int groups = 1,
    int dilation = 1,
    bool bias = true,
  }) {
    inner = child(
      'conv',
      MimiConv1d(inChannels, outChannels, ksize,
          stride: stride,
          padding: padding,
          groups: groups,
          dilation: dilation,
          bias: bias),
    );
  }

  late final MimiConv1d inner;

  MlxArray call(MlxArray x) => inner(x);
}

/// Pass-through wrapper registering the transposed conv under `convtr`
/// (python `NormConvTranspose1d`).
class NormConvTranspose1d extends Module {
  NormConvTranspose1d(
    int inChannels,
    int outChannels,
    int ksize, {
    int stride = 1,
    int padding = 0,
    int groups = 1,
    bool bias = true,
  }) {
    inner = child(
      'convtr',
      MimiConvTranspose1d(inChannels, outChannels, ksize,
          stride: stride, padding: padding, groups: groups, bias: bias),
    );
  }

  late final MimiConvTranspose1d inner;

  MlxArray call(MlxArray x) => inner(x);
}

/// Extra right-padding so the input length is a whole number of conv frames
/// (python `get_extra_padding_for_conv1d`).
int getExtraPaddingForConv1d(MlxArray xs,
    {required int ksize, required int stride, required int paddingTotal}) {
  final len = xs.shape[2];
  final base = len + paddingTotal - ksize;
  final nframes = (base > 0 ? base : 0) / stride + 1.0;
  final idealLen = (nframes.ceil() - 1) * stride + ksize - paddingTotal;
  final extra = idealLen - len;
  return extra > 0 ? extra : 0;
}

/// Removes [unpadL] from the front and [unpadR] from the back along the last
/// axis (python `unpad1d`).
MlxArray unpad1d(MlxArray xs, {required int unpadL, required int unpadR}) {
  final right = xs.shape[2] - unpadR;
  return xs.sliceAxis(2, begin: unpadL, end: right);
}

/// Causal streaming 1-D conv with edge/constant left padding (python
/// `StreamableConv1d`).
class StreamableConv1d extends Module {
  StreamableConv1d({
    required int inChannels,
    required int outChannels,
    required this.ksize,
    required this.stride,
    required this.dilation,
    required int groups,
    required bool bias,
    required this.causal,
    required this.padMode,
  }) : _outChannels = outChannels {
    conv = child(
      'conv',
      NormConv1d(inChannels, outChannels, ksize,
          stride: stride, groups: groups, dilation: dilation, bias: bias),
    );
  }

  final int ksize;
  final int stride;
  final int dilation;
  final bool causal;
  final String padMode;
  final int _outChannels;
  late final NormConv1d conv;

  MlxArray? _prevXs;
  bool _leftPadApplied = false;

  void resetState() {
    _prevXs?.dispose();
    _prevXs = null;
    _leftPadApplied = false;
  }

  /// Full-sequence forward `[B, Cin, L] -> [B, Cout, L']`.
  MlxArray call(MlxArray xNCL) {
    final kEff = (ksize - 1) * dilation + 1;
    final paddingTotal = kEff - stride;
    final extra = getExtraPaddingForConv1d(xNCL,
        ksize: kEff, stride: stride, paddingTotal: paddingTotal);
    final int padL;
    final int padR;
    if (causal) {
      padL = paddingTotal;
      padR = 0;
    } else {
      padR = paddingTotal ~/ 2;
      padL = paddingTotal - padR;
    }
    final xPad = padded(xNCL,
        low: <int>[0, 0, padL], high: <int>[0, 0, padR + extra], mode: padMode);
    final out = conv(xPad);
    xPad.dispose();
    return out;
  }

  /// Streaming step; input/output are NCL.
  MlxArray step(MlxArray xNCL) {
    final b = xNCL.shape[0];
    if (xNCL.shape[2] == 0) return zeros(<int>[b, _outChannels, 0]);

    final kEff = (ksize - 1) * dilation + 1;

    var x = xNCL;
    var ownsX = false;
    if (!_leftPadApplied) {
      _leftPadApplied = true;
      final padTotal = kEff - stride;
      x = padded(x,
          low: <int>[0, 0, padTotal], high: <int>[0, 0, 0], mode: padMode);
      ownsX = true;
    }
    if (_prevXs != null) {
      final cx = concatenated(<MlxArray>[_prevXs!, x], axis: 2);
      if (ownsX) x.dispose();
      x = cx;
      ownsX = true;
    }

    final l = x.shape[2];
    final base = l + stride - kEff;
    final nframes = (base > 0 ? base : 0) ~/ stride;
    if (nframes > 0) {
      final offset = nframes * stride;
      final tail = x.sliceAxis(2, begin: offset);
      _prevXs?.dispose();
      _prevXs = tail;

      final inLen = (nframes - 1) * stride + kEff;
      final keep = x.sliceAxis(2, begin: 0, end: inLen);
      if (ownsX) x.dispose();
      final out = conv(keep);
      keep.dispose();
      return out;
    } else {
      _prevXs?.dispose();
      _prevXs = ownsX ? x : _copy(x);
      return zeros(<int>[b, _outChannels, 0]);
    }
  }
}

/// Causal streaming transposed 1-D conv with overlap-add (python
/// `StreamableConvTranspose1d`).
class StreamableConvTranspose1d extends Module {
  StreamableConvTranspose1d({
    required int inChannels,
    required int outChannels,
    required this.ksize,
    required this.stride,
    required int groups,
    required bool bias,
    required this.causal,
  }) : _outChannels = outChannels {
    convtr = child(
      'convtr',
      NormConvTranspose1d(inChannels, outChannels, ksize,
          stride: stride, groups: groups, bias: bias),
    );
  }

  final int ksize;
  final int stride;
  final bool causal;
  final int _outChannels;
  late final NormConvTranspose1d convtr;

  MlxArray? _prevYs;

  void resetState() {
    _prevYs?.dispose();
    _prevYs = null;
  }

  /// Full-sequence forward `[B, Cin, L] -> [B, Cout, L']`.
  MlxArray call(MlxArray xNCL) {
    final paddingTotal = math.max(ksize - stride, 0);
    final y = convtr(xNCL);
    final int unL;
    final int unR;
    if (causal) {
      unL = 0;
      unR = paddingTotal;
    } else {
      unR = paddingTotal ~/ 2;
      unL = paddingTotal - unR;
    }
    final out = unpad1d(y, unpadL: unL, unpadR: unR);
    y.dispose();
    return out;
  }

  /// Streaming step; input/output are NCL. Overlap-adds the held tail (bias
  /// subtracted once, since it is re-added by the next convtr) and stashes the
  /// last `ksize - stride` samples.
  MlxArray step(MlxArray xNCL) {
    final b = xNCL.shape[0];
    if (xNCL.shape[2] == 0) return zeros(<int>[b, _outChannels, 0]);

    var y = convtr(xNCL);
    final ot = y.shape[2];

    final oldPrev = _prevYs;
    if (oldPrev != null) {
      final pt = oldPrev.shape[2];
      var prev = oldPrev;
      MlxArray? prevAdj;
      final biasArr = convtr.inner.bias;
      if (biasArr != null) {
        final br = biasArr.reshaped(<int>[1, biasArr.shape[0], 1]);
        prevAdj = subtract(prev, br);
        br.dispose();
        prev = prevAdj;
      }
      final head = y.sliceAxis(2, begin: 0, end: pt);
      final tail = y.sliceAxis(2, begin: pt);
      final combined = add(head, prev);
      head.dispose();
      final newY = concatenated(<MlxArray>[combined, tail], axis: 2);
      combined.dispose();
      tail.dispose();
      prevAdj?.dispose();
      y.dispose();
      y = newY;
    }

    final invalid = ksize - stride;
    final splitIdx = math.max(ot - invalid, 0);
    final valid = y.sliceAxis(2, begin: 0, end: splitIdx);
    final newPrev = y.sliceAxis(2, begin: splitIdx);
    oldPrev?.dispose();
    _prevYs = newPrev;
    y.dispose();
    return valid;
  }
}

/// Depthwise-stride downsampler (python `ConvDownsample1d`).
class ConvDownsample1d extends Module {
  ConvDownsample1d({required int stride, required int dim, required bool causal}) {
    conv = child(
      'conv',
      StreamableConv1d(
        inChannels: dim,
        outChannels: dim,
        ksize: 2 * stride,
        stride: stride,
        dilation: 1,
        groups: 1,
        bias: false,
        causal: causal,
        padMode: 'edge',
      ),
    );
  }

  late final StreamableConv1d conv;

  void resetState() => conv.resetState();
  MlxArray call(MlxArray x) => conv(x);
  MlxArray step(MlxArray x) => conv.step(x);
}

/// Depthwise-stride transposed upsampler (python `ConvTrUpsample1d`).
class ConvTrUpsample1d extends Module {
  ConvTrUpsample1d({required int stride, required int dim, required bool causal}) {
    convtr = child(
      'convtr',
      StreamableConvTranspose1d(
        inChannels: dim,
        outChannels: dim,
        ksize: 2 * stride,
        stride: stride,
        groups: dim,
        bias: false,
        causal: causal,
      ),
    );
  }

  late final StreamableConvTranspose1d convtr;

  void resetState() => convtr.resetState();
  MlxArray call(MlxArray x) => convtr(x);
  MlxArray step(MlxArray x) => convtr.step(x);
}

/// Buffered elementwise add for streaming residuals (python `StreamingAdd`).
///
/// Holds partial tails when the two operands have unequal streaming lengths.
class StreamingAdd extends Module {
  MlxArray? _lhs;
  MlxArray? _rhs;

  void resetState() {
    _lhs?.dispose();
    _rhs?.dispose();
    _lhs = null;
    _rhs = null;
  }

  MlxArray step(MlxArray lhs, MlxArray rhs) {
    var l = lhs;
    var r = rhs;
    var ownsL = false;
    var ownsR = false;
    if (_lhs != null) {
      final cl = concatenated(<MlxArray>[_lhs!, l], axis: 2);
      _lhs!.dispose();
      _lhs = null;
      l = cl;
      ownsL = true;
    }
    if (_rhs != null) {
      final cr = concatenated(<MlxArray>[_rhs!, r], axis: 2);
      _rhs!.dispose();
      _rhs = null;
      r = cr;
      ownsR = true;
    }

    final ll = l.shape[2];
    final rl = r.shape[2];
    MlxArray out;
    if (ll == rl) {
      out = add(l, r);
    } else if (ll < rl) {
      final rHead = r.sliceAxis(2, begin: 0, end: ll);
      _rhs = r.sliceAxis(2, begin: ll);
      out = add(l, rHead);
      rHead.dispose();
    } else {
      final lHead = l.sliceAxis(2, begin: 0, end: rl);
      _lhs = l.sliceAxis(2, begin: rl);
      out = add(lHead, r);
      lHead.dispose();
    }
    if (ownsL) l.dispose();
    if (ownsR) r.dispose();
    return out;
  }
}

/// Deep copy of [x] (materialize as an independent owned array).
MlxArray _copy(MlxArray x) => x + 0;
