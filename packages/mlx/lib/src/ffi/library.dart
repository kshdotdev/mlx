import 'dart:ffi';
import 'dart:io';

import 'native_version.dart';

/// File names of the artifacts produced by `dart run mlx:setup` (and, for repo
/// development, `tools/build_mlx_c.sh`).
const String _libmlxcName = 'libmlxc.dylib';
const String _shimName = 'libmlxc_dart_shim.dylib';
const String _metallibName = 'mlx.metallib';

/// The command a pub consumer runs to provision the native artifacts.
const String _setupCommand = 'dart run mlx:setup';

/// The resolved location of the mlx-c native artifacts.
///
/// All four artifacts (`libmlxc.dylib`, `libmlxc_dart_shim.dylib`,
/// `mlx.metallib`, and `libmlx.dylib` — the last loaded implicitly via
/// `@loader_path`) live in a single directory. MLX resolves its Metal kernels
/// from the directory next to `libmlxc.dylib` at runtime, so `mlx.metallib`
/// MUST be colocated or the first `eval` fails opaquely.
class MlxPaths {
  MlxPaths(this.dir)
      : libmlxc = File('${dir.path}/$_libmlxcName'),
        shim = File('${dir.path}/$_shimName'),
        metallib = File('${dir.path}/$_metallibName');

  /// The directory holding the artifacts.
  final Directory dir;

  /// `libmlxc.dylib` — mlx-c plus the vendored MLX core.
  final File libmlxc;

  /// `libmlxc_dart_shim.dylib` — the boxing + error-capture shim.
  final File shim;

  /// `mlx.metallib` — the compiled Metal kernels, resolved at runtime.
  final File metallib;
}

MlxPaths? _cached;

/// Whether [dir] holds the `libmlxc.dylib` we load from.
bool _hasLib(Directory dir) => File('${dir.path}/$_libmlxcName').existsSync();

/// Pure search-order resolution: returns the first candidate directory that
/// contains `libmlxc.dylib`, or `null` if none do.
///
/// Factored out of [_resolve] so the ordering can be unit-tested against fake
/// directories without a real native build. [attempted] (when supplied) is
/// populated with every candidate path considered, in order, for diagnostics.
///
/// Order:
///   1. `MLX_C_LIB` — a FILE path to `libmlxc.dylib`; its parent is the dir.
///   2. The user cache `mlxUserCacheDir(env)` — where `dart run mlx:setup`
///      installs the artifacts (this is the pub-consumer path). Honors the
///      `MLX_DART_CACHE` override.
///   3. Package-relative walk-up from [current]: `native/lib/` (running from
///      `packages/mlx`) or `packages/mlx/native/lib/` (running from the repo
///      root). This is the repo-development path.
///   4. `/opt/homebrew/lib`.
Directory? resolveMlxDir({
  required Map<String, String> env,
  required Directory current,
  bool Function(Directory) hasLib = _hasLib,
  List<String>? attempted,
}) {
  // (1) MLX_C_LIB env var — a file path to libmlxc.dylib.
  final envLib = env['MLX_C_LIB'];
  if (envLib != null && envLib.isNotEmpty) {
    final dir = File(envLib).parent;
    attempted?.add('${dir.path}  (from MLX_C_LIB=$envLib)');
    if (hasLib(dir)) return dir;
  }

  // (2) User cache populated by `dart run mlx:setup`.
  final cache = mlxUserCacheDir(env);
  attempted?.add('${cache.path}  (mlx:setup cache)');
  if (hasLib(cache)) return cache;

  // (3) Walk up from the current directory (repo development).
  var d = current.absolute;
  while (true) {
    for (final rel in const ['native/lib', 'packages/mlx/native/lib']) {
      final cand = Directory('${d.path}/$rel');
      attempted?.add(cand.path);
      if (hasLib(cand)) return cand;
    }
    final parent = d.parent;
    if (parent.path == d.path) break; // filesystem root
    d = parent;
  }

  // (4) Homebrew.
  final brew = Directory('/opt/homebrew/lib');
  attempted?.add(brew.path);
  if (hasLib(brew)) return brew;

  return null;
}

/// Resolves the native artifact directory, synchronously.
///
/// This is intentionally synchronous. A fully robust package-URI resolution
/// (`Isolate.resolvePackageUri`) is async and does not work under `dart test`;
/// the setup command uses it at build time, and the resulting user cache (2) is
/// what makes consumption from the pub cache work at load time.
MlxPaths resolveMlxPaths() => _cached ??= _resolve();

MlxPaths _resolve() {
  final attempted = <String>[];
  final dir = resolveMlxDir(
    env: Platform.environment,
    current: Directory.current,
    attempted: attempted,
  );
  if (dir != null) return _validate(dir);

  throw StateError(
    'Could not locate $_libmlxcName in any known location.\n'
    'Run `$_setupCommand` to provision the native artifacts.\n'
    'Tried:\n'
    '  ${attempted.join('\n  ')}',
  );
}

MlxPaths _validate(Directory dir) {
  final paths = MlxPaths(dir);
  if (!paths.metallib.existsSync()) {
    throw StateError(
      '$_metallibName is missing from ${dir.path}.\n'
      'MLX loads its Metal kernels from the directory next to $_libmlxcName, '
      'so $_metallibName must be colocated with the dylibs (a missing metallib '
      'is an opaque failure at the first eval). Re-provision with '
      '`$_setupCommand`.',
    );
  }
  return paths;
}

/// The two dynamic libraries the bindings look symbols up in.
///
/// mlx-c symbols (`mlx_*`) live in [mlxc]; the shim symbols (`mlxc_*`) live in
/// [shim]. `libmlx.dylib` is loaded implicitly by the dynamic loader via
/// `@loader_path` and is never opened explicitly.
typedef MlxLibraries = ({DynamicLibrary mlxc, DynamicLibrary shim});

/// Opens `libmlxc.dylib` and `libmlxc_dart_shim.dylib` from the resolved dir.
MlxLibraries openMlxLibraries() {
  final paths = resolveMlxPaths();
  final mlxc = DynamicLibrary.open(paths.libmlxc.path);
  final shim = DynamicLibrary.open(paths.shim.path);
  return (mlxc: mlxc, shim: shim);
}
