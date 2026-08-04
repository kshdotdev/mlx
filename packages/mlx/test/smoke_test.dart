// L0 smoke test for the packages/mlx core FFI layer.
//
// Exercises the loader, version string, MlxArray round-trips, a single op
// (astype), the error paths (both StateError from Dart and a real mlx-level
// MlxException surfaced through the shim error handler), disposal semantics,
// and finalizer pressure.
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx/src/ffi/library.dart' show resolveMlxPaths;
import 'package:mlx/src/ffi/native_version.dart'
    show expectedMlxVersionPrefix, mlxcTag;
import 'package:test/test.dart';

// The mlx-c/MLX pin is a single source of truth in
// `lib/src/ffi/native_version.dart` ([mlxcTag] + [expectedMlxVersionPrefix]):
// `bin/setup.dart` and `tools/build_mlx_c.sh` build that tag, and this L0 test
// is the checked-in drift tripwire. The full built pin lives in the gitignored
// `.mlx_c_version` manifest; this constant is what survives in git.

void main() {
  group('loader', () {
    test('resolves a complete native artifact directory', () {
      final paths = resolveMlxPaths();
      expect(paths.dir.existsSync(), isTrue,
          reason: 'resolved artifact dir must exist');
      expect(paths.libmlxc.existsSync(), isTrue,
          reason: 'libmlxc.dylib must exist in the artifact dir');
      expect(paths.shim.existsSync(), isTrue,
          reason: 'libmlxc_dart_shim.dylib must exist in the artifact dir');
      expect(paths.libmlx.existsSync(), isTrue,
          reason: 'libmlx.dylib must exist in the artifact dir');
      expect(paths.metallib.existsSync(), isTrue,
          reason: 'mlx.metallib must be colocated with the dylibs');
    });
  });

  group('version', () {
    test('mlxVersion() returns a non-empty string', () {
      final v = mlxVersion();
      expect(v, isNotEmpty);
      // ignore: avoid_print
      print('mlx version: $v');
    });

    test('mlxVersion() matches the pinned MLX core prefix (drift tripwire)', () {
      // Runtime tripwire for mlx-c/MLX drift: the built native lib must report
      // the MLX core version vendored by the pinned mlx-c (see
      // [expectedMlxVersionPrefix] and the gitignored .mlx_c_version manifest).
      final v = mlxVersion();
      expect(v, startsWith(expectedMlxVersionPrefix),
          reason: 'MLX core $v drifted from the pin ($mlxcTag → '
              '$expectedMlxVersionPrefix.x) — re-provision native libs '
              '(`dart run mlx:setup` / `make setup`) or, if the mlx-c pin in '
              'native_version.dart was bumped deliberately, update '
              'expectedMlxVersionPrefix to match.');
    });
  });

  group('MlxArray.fromFloat32 round-trip', () {
    test('shape / ndim / size / dtype are correct and data round-trips', () {
      final data = Float32List.fromList([1, 2, 3, 4, 5, 6]);
      final a = MlxArray.fromFloat32(data, [2, 3]);
      expect(a.shape, [2, 3]);
      expect(a.ndim, 2);
      expect(a.size, 6);
      expect(a.dtype, DType.float32);
      expect(a.toFloat32List(), data);
      a.dispose();
    });

    test('defaults to a 1-D shape', () {
      final a = MlxArray.fromFloat32(Float32List.fromList([1, 2, 3]));
      expect(a.shape, [3]);
      expect(a.ndim, 1);
      a.dispose();
    });
  });

  group('MlxArray.fromInt32 round-trip', () {
    test('int32 data round-trips', () {
      final data = Int32List.fromList([10, 20, 30]);
      final a = MlxArray.fromInt32(data, [3]);
      expect(a.dtype, DType.int32);
      expect(a.toInt32List(), data);
      a.dispose();
    });
  });

  group('astype + scalar item', () {
    test('float32 -> float16 -> float32 stays within 1e-3', () {
      final a = MlxArray.fromFloat32(Float32List.fromList([1.5, 2.25, -3.75]));
      final half = a.astype(DType.float16);
      expect(half.dtype, DType.float16);
      final back = half.astype(DType.float32);
      final out = back.toFloat32List();
      expect(out[0], closeTo(1.5, 1e-3));
      expect(out[1], closeTo(2.25, 1e-3));
      expect(out[2], closeTo(-3.75, 1e-3));
      a.dispose();
      half.dispose();
      back.dispose();
    });

    test('scalar item() reads back a single value', () {
      final s = MlxArray.scalar(42.5);
      expect(s.item(), closeTo(42.5, 1e-6));
      s.dispose();
    });
  });

  group('error paths', () {
    test('item() on a non-scalar surfaces a real mlx error as MlxException',
        () {
      final a = MlxArray.fromFloat32(Float32List.fromList([1, 2, 3]));
      expect(
        () => a.item(),
        throwsA(isA<MlxException>()
            .having((e) => e.message, 'message', isNotEmpty)),
      );
      a.dispose();
    });

    test('use after dispose throws StateError', () {
      final a = MlxArray.fromFloat32(Float32List.fromList([1, 2, 3]));
      a.dispose();
      expect(() => a.astype(DType.float16), throwsStateError);
    });

    test('double dispose is a no-op', () {
      final a = MlxArray.fromFloat32(Float32List.fromList([1, 2, 3]));
      a.dispose();
      expect(a.dispose, returnsNormally);
    });
  });

  group('finalizer pressure', () {
    test('allocating 10k small arrays without dispose does not crash', () {
      for (var i = 0; i < 10000; i++) {
        final a = MlxArray.fromFloat32(Float32List.fromList([i.toDouble()]));
        expect(a.size, 1);
        // Intentionally no dispose(): rely on the NativeFinalizer.
      }
    });
  });
}
