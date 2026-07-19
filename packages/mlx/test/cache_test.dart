import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Unit tests for [KvCacheSimple]: 256-block growth boundaries, trim, and the
/// directly-settable state/offset (PocketTTS mutates them for cache slicing).
void main() {
  // A [B, H, T, D] chunk of `T` tokens with deterministic, per-token values.
  MlxArray chunk(int t, {int b = 1, int h = 2, int d = 3}) =>
      randomNormal(<int>[b, h, t, d]);

  test('single update returns full live region; offset advances', () {
    final cache = KvCacheSimple();
    final k = chunk(5);
    final v = chunk(5);
    final (rk, rv) = cache.update(k, v);
    expect(cache.offset, 5);
    expect(rk.shape, <int>[1, 2, 5, 3]);
    expect(rv.shape, <int>[1, 2, 5, 3]);
    expectAllClose(rk, k);
    expectAllClose(rv, v);
    rk.dispose();
    rv.dispose();
    k.dispose();
    v.dispose();
    cache.dispose();
  });

  test('growth boundaries: capacity grows in 256-token blocks (255/256/257)',
      () {
    final cache = KvCacheSimple();

    final k1 = chunk(255);
    final (a, b) = cache.update(k1, chunk(255));
    expect(cache.offset, 255);
    expect(cache.keys!.shape[2], 256); // one block
    a.dispose();
    b.dispose();

    final (c, d) = cache.update(chunk(1), chunk(1));
    expect(cache.offset, 256);
    expect(cache.keys!.shape[2], 256); // fits, no growth
    c.dispose();
    d.dispose();

    final (e, f) = cache.update(chunk(1), chunk(1));
    expect(cache.offset, 257);
    expect(cache.keys!.shape[2], 512); // grew by a block
    expect(e.shape[2], 257); // returned view is the live region
    e.dispose();
    f.dispose();
    k1.dispose();
    cache.dispose();
  });

  test('chunked updates reconstruct the full sequence (across growth)', () {
    final full = chunk(257);
    // Batch reference.
    final ref = KvCacheSimple();
    final (rk, _) = ref.update(full, full);

    // Chunked: 100 + 100 + 57 tokens.
    final cache = KvCacheSimple();
    MlxArray? last;
    var start = 0;
    for (final len in const [100, 100, 57]) {
      final part = full.sliceAxis(2, begin: start, end: start + len);
      final (out, outv) = cache.update(part, part);
      outv.dispose();
      last?.dispose();
      last = out;
      part.dispose();
      start += len;
    }
    expect(cache.offset, 257);
    expect(last!.shape[2], 257);
    expectAllClose(last, rk); // step-wise growth == batch
    last.dispose();
    rk.dispose();
    full.dispose();
    ref.dispose();
    cache.dispose();
  });

  test('trim moves offset back and reports the amount', () {
    final cache = KvCacheSimple();
    final (a, b) = cache.update(chunk(10), chunk(10));
    a.dispose();
    b.dispose();
    expect(cache.trim(3), 3);
    expect(cache.offset, 7);
    expect(cache.trim(100), 7); // clamped to offset
    expect(cache.offset, 0);
    cache.dispose();
  });

  test('directly-settable state round-trips keys/values and offset', () {
    final cache = KvCacheSimple();
    final k = chunk(4);
    final v = chunk(4);
    cache.state = (k, v);
    expect(cache.offset, 4);
    final s = cache.state!;
    expectAllClose(s.$1, k);
    expectAllClose(s.$2, v);
    s.$1.dispose();
    s.$2.dispose();
    cache.dispose();
  });

  test('reset clears buffers and offset', () {
    final cache = KvCacheSimple();
    final (a, b) = cache.update(chunk(3), chunk(3));
    a.dispose();
    b.dispose();
    cache.reset();
    expect(cache.offset, 0);
    expect(cache.keys, isNull);
    expect(cache.values, isNull);
  });
}
