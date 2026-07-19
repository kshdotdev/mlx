import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';

/// Channels-last convolution ops (`mlx/c/ops.h` conv1d/conv2d). Weight layouts
/// match python mlx: conv1d weight `[Cout, K, Cin/groups]`, conv2d weight
/// `[Cout, KH, KW, Cin/groups]`.

/// A `(height, width)`-style pair for the 2-D conv spatial arguments.
typedef IntPair = (int, int);

/// Normalizes an [int] (applied to both spatial dims) or an [IntPair] to an
/// [IntPair]. Used by the Conv2d layer to accept `3` or `(3, 3)`.
IntPair asIntPair(Object value) {
  if (value is int) return (value, value);
  if (value is IntPair) return value;
  throw ArgumentError('Expected an int or (int, int), got ${value.runtimeType}.');
}

/// 1-D convolution over a channels-last input `[N, L, Cin]` with weight
/// `[Cout, K, Cin/groups]`.
MlxArray conv1d(
  MlxArray input,
  MlxArray weight, {
  int stride = 1,
  int padding = 0,
  int dilation = 1,
  int groups = 1,
}) =>
    MlxArray.fromOp(
      'conv1d',
      (res) => b.mlx_conv1d(res, input.native, weight.native, stride, padding,
          dilation, groups, defaultStream.native),
    );

/// 1-D transposed convolution over a channels-last input `[N, L, Cin]` with
/// weight `[Cout, K, Cin/groups]` (python `mlx.conv_transpose1d`). The v0.31-era
/// C op takes `stride`, `padding`, `dilation`, `output_padding` and `groups`;
/// `groups > 1` is supported natively (depthwise transposed conv uses
/// `groups == Cin == Cout` with weight `[Cout, K, 1]`).
MlxArray convTranspose1d(
  MlxArray input,
  MlxArray weight, {
  int stride = 1,
  int padding = 0,
  int dilation = 1,
  int outputPadding = 0,
  int groups = 1,
}) =>
    MlxArray.fromOp(
      'convTranspose1d',
      (res) => b.mlx_conv_transpose1d(res, input.native, weight.native, stride,
          padding, dilation, outputPadding, groups, defaultStream.native),
    );

/// 2-D convolution over a channels-last input `[N, H, W, Cin]` with weight
/// `[Cout, KH, KW, Cin/groups]`. Spatial args are `(h, w)` pairs.
MlxArray conv2d(
  MlxArray input,
  MlxArray weight, {
  IntPair stride = (1, 1),
  IntPair padding = (0, 0),
  IntPair dilation = (1, 1),
  int groups = 1,
}) =>
    MlxArray.fromOp(
      'conv2d',
      (res) => b.mlx_conv2d(res, input.native, weight.native, stride.$1,
          stride.$2, padding.$1, padding.$2, dilation.$1, dilation.$2, groups,
          defaultStream.native),
    );
