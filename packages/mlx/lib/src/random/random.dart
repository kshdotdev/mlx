import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/dtype.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import '../ops/util.dart';

/// Random number ops from `mlx/c/random.h`.

/// Seeds MLX's global (implicit) PRNG state with [seed] (`mx.random.seed`).
///
/// The global generator is a counter-based Threefry stream that is deterministic
/// across bindings of the same MLX core version: after `randomSeed(s)` the
/// key-less [randomNormal] / `categorical` draws reproduce the exact values that
/// `mx.random.seed(s)` produces in python MLX.
void randomSeed(int seed) => b.mlx_random_seed(seed);

/// Samples a normal (Gaussian) array of [shape] with mean [loc] and standard
/// deviation [scale] (`mx.random.normal`). When [key] is null the draw advances
/// MLX's global state (see [randomSeed]); pass an explicit [key] (see
/// [randomKey]) for a reproducible, side-effect-free stream.
MlxArray randomNormal(
  List<int> shape, {
  DType dtype = DType.float32,
  double loc = 0,
  double scale = 1,
  MlxArray? key,
}) {
  final mlx_array keyArr = key == null ? b.mlx_array_new() : key.native;
  return using((Arena arena) {
    final shapePtr = intVec(arena, shape);
    return MlxArray.fromOp(
      'randomNormal',
      (res) => b.mlx_random_normal(res, shapePtr, shape.length,
          dtype.toNativeEnum(), loc, scale, keyArr, defaultStream.native),
    );
  });
}

/// Returns a PRNG key array seeded with [seed].
///
/// Wraps `mlx_random_key`. The key is an `uint32[2]` array that MLX threads
/// through the counter-based generator; two calls with the same [seed] produce
/// identical keys (and therefore identical draws). This mirrors
/// `mx.random.key(seed)` in Python MLX.
MlxArray randomKey(int seed) =>
    MlxArray.fromOp('randomKey', (res) => b.mlx_random_key(res, seed));

/// Samples class indices from unnormalized log-probabilities [logits].
///
/// Wraps `mlx_random_categorical`. One sample is drawn along [axis] (default the
/// last), so the result drops that axis (e.g. `[B, V]` logits → `[B]` indices,
/// dtype uint32). When [key] is null MLX advances its implicit global state;
/// pass an explicit [key] (see [randomKey]) for reproducible draws. Mirrors
/// `mx.random.categorical(logits, axis=axis, key=key)`.
MlxArray categorical(MlxArray logits, {int axis = -1, MlxArray? key}) {
  final ax = normalizeAxis(axis, logits.ndim);
  final mlx_array keyArr = key == null ? b.mlx_array_new() : key.native;
  return MlxArray.fromOp(
    'categorical',
    (res) => b.mlx_random_categorical(
        res, logits.native, ax, keyArr, defaultStream.native),
  );
}
