import 'dart:ffi';
import 'dart:io';

/// File names of the artifacts produced by `tools/build_mlx_c.sh`.
const String _libmlxcName = 'libmlxc.dylib';
const String _shimName = 'libmlxc_dart_shim.dylib';
const String _metallibName = 'mlx.metallib';
const String _buildScript = 'tools/build_mlx_c.sh';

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

/// Resolves the native artifact directory, synchronously.
///
/// Search order:
///   1. `MLX_C_LIB` — a FILE path to `libmlxc.dylib`; its parent is the dir.
///   2. Package-relative: walk up from [Directory.current] looking for either
///      `native/lib/` (running from `packages/mlx`) or
///      `packages/mlx/native/lib/` (running from the repo root). This covers
///      repo-local development and `dart test` from either directory.
///   3. `/opt/homebrew/lib`.
///
/// This is intentionally synchronous. A fully robust package-URI resolution
/// (`Isolate.resolvePackageUri`) is async and does not work under `dart test`;
/// revisit when packaging (a `hook/build.dart`) lands post-milestone.
MlxPaths resolveMlxPaths() => _cached ??= _resolve();

MlxPaths _resolve() {
  final attempted = <String>[];

  bool hasLib(Directory d) => File('${d.path}/$_libmlxcName').existsSync();

  // (1) MLX_C_LIB env var — a file path to libmlxc.dylib.
  final env = Platform.environment['MLX_C_LIB'];
  if (env != null && env.isNotEmpty) {
    final dir = File(env).parent;
    attempted.add('${dir.path}  (from MLX_C_LIB=$env)');
    if (hasLib(dir)) return _validate(dir);
  }

  // (2) Walk up from the current directory.
  var d = Directory.current.absolute;
  while (true) {
    for (final rel in const ['native/lib', 'packages/mlx/native/lib']) {
      final cand = Directory('${d.path}/$rel');
      attempted.add(cand.path);
      if (hasLib(cand)) return _validate(cand);
    }
    final parent = d.parent;
    if (parent.path == d.path) break; // filesystem root
    d = parent;
  }

  // (3) Homebrew.
  final brew = Directory('/opt/homebrew/lib');
  attempted.add(brew.path);
  if (hasLib(brew)) return _validate(brew);

  throw StateError(
    'Could not locate $_libmlxcName in any known location. Tried:\n'
    '  ${attempted.join('\n  ')}\n'
    'Build the native artifacts first: `bash $_buildScript`.',
  );
}

MlxPaths _validate(Directory dir) {
  final paths = MlxPaths(dir);
  if (!paths.metallib.existsSync()) {
    throw StateError(
      '$_metallibName is missing from ${dir.path}.\n'
      'MLX loads its Metal kernels from the directory next to $_libmlxcName, '
      'so $_metallibName must be colocated with the dylibs (a missing metallib '
      'is an opaque failure at the first eval). Rebuild with '
      '`bash $_buildScript`.',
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
