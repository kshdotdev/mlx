import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

/// Unit tests for the hand-written `mlx/c/memory.h` bindings.
///
/// [setCacheLimit] is the one with an out-param contract worth pinning: mlx-c's
/// `mlx_set_cache_limit(size_t* res, size_t limit)` returns the PREVIOUS limit
/// through `res`, which is what lets a caller restore it. Every case here
/// restores the limit it found, so the process-global setting does not leak
/// into another suite (test files get their own isolate, but the MLX backend
/// state is per-process).
void main() {
  test('setCacheLimit returns the previous limit', () {
    final original = setCacheLimit(64 * 1024 * 1024);
    addTearDown(() => setCacheLimit(original));

    // The second call reports what the first one installed.
    expect(setCacheLimit(32 * 1024 * 1024), 64 * 1024 * 1024);
    expect(setCacheLimit(64 * 1024 * 1024), 32 * 1024 * 1024);
  });

  test('a zero limit disables buffer caching and is restorable', () {
    final original = setCacheLimit(0);
    addTearDown(() => setCacheLimit(original));
    expect(setCacheLimit(original), 0);
  });

  test('a negative limit is rejected before reaching the C API', () {
    expect(() => setCacheLimit(-1), throwsArgumentError);
  });

  test('allocation still works under a tight cache limit', () {
    final original = setCacheLimit(1024);
    addTearDown(() => setCacheLimit(original));

    final a = ones(<int>[64, 64]);
    final b = add(a, a);
    eval(<MlxArray>[b]);
    expect(b.shape, <int>[64, 64]);
    a.dispose();
    b.dispose();
    clearCache();
  });

  test('peak memory tracking resets', () {
    resetPeakMemory();
    final a = ones(<int>[256, 256]);
    eval(<MlxArray>[a]);
    expect(peakMemoryBytes(), greaterThan(0));
    a.dispose();
  });
}
