import '../core/array.dart';
import '../ops/convolution.dart';
import '../ops/creation.dart';
import '../ops/ops.dart';
import 'module.dart';

/// 1-D convolution over a channels-last input `[N, L, Cin]` (python
/// `mlx.nn.Conv1d`). Parameters: `weight` `[Cout, K, Cin/groups]` and optional
/// `bias` `[Cout]`.
class Conv1d extends Module {
  Conv1d(
    int inChannels,
    int outChannels,
    int kernelSize, {
    int stride = 1,
    int padding = 0,
    int dilation = 1,
    int groups = 1,
    bool bias = true,
  })  : _stride = stride,
        _padding = padding,
        _dilation = dilation,
        _groups = groups {
    param('weight', zeros(<int>[outChannels, kernelSize, inChannels ~/ groups]));
    if (bias) param('bias', zeros(<int>[outChannels]));
  }

  final int _stride;
  final int _padding;
  final int _dilation;
  final int _groups;

  MlxArray call(MlxArray x) {
    final y = conv1d(
      x,
      paramOf('weight')!,
      stride: _stride,
      padding: _padding,
      dilation: _dilation,
      groups: _groups,
    );
    final bias = paramOf('bias');
    if (bias == null) return y;
    // bias [Cout] broadcasts over the trailing channel axis.
    final out = add(y, bias);
    y.dispose();
    return out;
  }
}

/// 2-D convolution over a channels-last input `[N, H, W, Cin]` (python
/// `mlx.nn.Conv2d`). Parameters: `weight` `[Cout, KH, KW, Cin/groups]` and
/// optional `bias` `[Cout]`. Spatial arguments accept an [int] (same for both
/// dims) or an `(int, int)` [IntPair].
class Conv2d extends Module {
  Conv2d(
    int inChannels,
    int outChannels,
    Object kernelSize, {
    Object stride = 1,
    Object padding = 0,
    Object dilation = 1,
    int groups = 1,
    bool bias = true,
  })  : _stride = asIntPair(stride),
        _padding = asIntPair(padding),
        _dilation = asIntPair(dilation),
        _groups = groups {
    final (kh, kw) = asIntPair(kernelSize);
    param('weight',
        zeros(<int>[outChannels, kh, kw, inChannels ~/ groups]));
    if (bias) param('bias', zeros(<int>[outChannels]));
  }

  final IntPair _stride;
  final IntPair _padding;
  final IntPair _dilation;
  final int _groups;

  MlxArray call(MlxArray x) {
    final y = conv2d(
      x,
      paramOf('weight')!,
      stride: _stride,
      padding: _padding,
      dilation: _dilation,
      groups: _groups,
    );
    final bias = paramOf('bias');
    if (bias == null) return y;
    final out = add(y, bias);
    y.dispose();
    return out;
  }
}
