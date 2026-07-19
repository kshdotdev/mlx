import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import '../ops/util.dart';

/// A simple growing key/value cache for autoregressive / streaming attention,
/// replicating `mlx_lm.models.cache.KVCache` (and Swift's `KVCacheSimple`).
///
/// Keys and values are stored as `[B, H, capacity, D]` buffers that grow in
/// blocks of [step] (256) tokens. [offset] tracks how many tokens are live;
/// [update] appends a chunk and returns views over `[.., ..offset, ..]`.
///
/// [keys], [values] and [offset] are public and directly mutable: PocketTTS
/// slices the cache by reassigning them (and the [state] getter/setter mirrors
/// the python property). The cache owns [keys]/[values] — replacing them via
/// [update]/[state]/[reset] disposes the superseded buffers.
class KvCacheSimple {
  /// Block size for buffer growth (matches python `KVCache.step`).
  static const int step = 256;

  /// The key buffer `[B, H, capacity, Dk]`, or null before the first update.
  MlxArray? keys;

  /// The value buffer `[B, H, capacity, Dv]`, or null before the first update.
  MlxArray? values;

  /// Number of live tokens along the sequence axis.
  int offset = 0;

  /// Appends [k]/[v] (`[B, H, T, D]`) and returns views over the live region
  /// `[.., ..offset, ..]` (`offset` after the append). The buffers grow in
  /// [step]-token blocks; a prior [trim] that left `offset` mid-block is
  /// reconciled before growing, exactly as python's `update_and_fetch`.
  (MlxArray, MlxArray) update(MlxArray k, MlxArray v) {
    final prev = offset;
    final t = k.shape[2];
    final cap = keys?.shape[2] ?? 0;

    if (keys == null || (prev + t) > cap) {
      final b0 = k.shape[0];
      final h = k.shape[1];
      final kd = k.shape[3];
      final vd = v.shape[3];
      final nSteps = (step + t - 1) ~/ step;
      final newCap = nSteps * step;
      final newK = zeros(<int>[b0, h, newCap, kd], dtype: k.dtype);
      final newV = zeros(<int>[b0, h, newCap, vd], dtype: v.dtype);
      if (keys != null) {
        var oldK = keys!;
        var oldV = values!;
        if (prev % step != 0) {
          // A trim left stale rows past `prev`; drop them before concatenating.
          final tk = oldK.sliceAxis(2, end: prev);
          final tv = oldV.sliceAxis(2, end: prev);
          oldK.dispose();
          oldV.dispose();
          oldK = tk;
          oldV = tv;
        }
        final ck = concatenated(<MlxArray>[oldK, newK], axis: 2);
        final cv = concatenated(<MlxArray>[oldV, newV], axis: 2);
        oldK.dispose();
        oldV.dispose();
        newK.dispose();
        newV.dispose();
        keys = ck;
        values = cv;
      } else {
        keys = newK;
        values = newV;
      }
    }

    offset += t;
    final uk = _sliceUpdateAxis2(keys!, k, prev, offset);
    keys!.dispose();
    keys = uk;
    final uv = _sliceUpdateAxis2(values!, v, prev, offset);
    values!.dispose();
    values = uv;

    return (
      keys!.sliceAxis(2, begin: 0, end: offset),
      values!.sliceAxis(2, begin: 0, end: offset),
    );
  }

  /// Drops the last [n] tokens (clamped to [offset]) by moving [offset] back,
  /// without shrinking the buffer. Returns the number actually trimmed.
  int trim(int n) {
    final trimmed = n < offset ? n : offset;
    offset -= trimmed;
    return trimmed;
  }

  /// The live `(keys, values)` region, or null if empty. Mirrors python's
  /// `state`: returns the full buffers when `offset == capacity`, else a slice.
  (MlxArray, MlxArray)? get state {
    if (keys == null) return null;
    if (offset == keys!.shape[2]) {
      return (
        keys!.sliceAxis(2, begin: 0, end: offset),
        values!.sliceAxis(2, begin: 0, end: offset),
      );
    }
    return (
      keys!.sliceAxis(2, begin: 0, end: offset),
      values!.sliceAxis(2, begin: 0, end: offset),
    );
  }

  /// Replaces the buffers with [v] and sets [offset] to their sequence length
  /// (python `state` setter). Disposes the superseded buffers.
  set state((MlxArray, MlxArray) v) {
    keys?.dispose();
    values?.dispose();
    keys = v.$1;
    values = v.$2;
    offset = v.$1.shape[2];
  }

  /// Clears the cache (disposes buffers, resets [offset] to 0).
  void reset() {
    keys?.dispose();
    values?.dispose();
    keys = null;
    values = null;
    offset = 0;
  }

  /// Alias of [reset]; frees the owned buffers.
  void dispose() => reset();

  /// Writes [update] into `dst[.., start:stop, ..]` (axis 2) and returns the
  /// resulting array. `dst` is left untouched (caller disposes it).
  static MlxArray _sliceUpdateAxis2(MlxArray dst, MlxArray update, int start,
      int stop) {
    final s = dst.shape;
    final startIdx = <int>[0, 0, start, 0];
    final stopIdx = <int>[s[0], s[1], stop, s[3]];
    final strides = <int>[1, 1, 1, 1];
    return using((Arena arena) {
      final startPtr = intVec(arena, startIdx);
      final stopPtr = intVec(arena, stopIdx);
      final stridePtr = intVec(arena, strides);
      return MlxArray.fromOp(
        'sliceUpdate',
        (res) => b.mlx_slice_update(res, dst.native, update.native, startPtr,
            startIdx.length, stopPtr, stopIdx.length, stridePtr, strides.length,
            defaultStream.native),
      );
    });
  }
}
