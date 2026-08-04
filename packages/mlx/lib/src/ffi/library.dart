import 'dart:ffi';
import 'dart:io';

import 'native_artifacts.dart';
import 'native_version.dart';

/// File names of the artifacts produced by `dart run mlx:setup` (and, for repo
/// development, `tools/build_mlx_c.sh`).
const String _libmlxcName = 'libmlxc.dylib';
const String _shimName = 'libmlxc_dart_shim.dylib';
const String _metallibName = 'mlx.metallib';
const String _libmlxName = 'libmlx.dylib';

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
      libmlx = File('${dir.path}/$_libmlxName'),
      metallib = File('${dir.path}/$_metallibName');

  /// The directory holding the artifacts.
  final Directory dir;

  /// `libmlxc.dylib` — mlx-c plus the vendored MLX core.
  final File libmlxc;

  /// `libmlxc_dart_shim.dylib` — the boxing + error-capture shim.
  final File shim;

  /// `libmlx.dylib` — loaded transitively through `@loader_path`.
  final File libmlx;

  /// `mlx.metallib` — the compiled Metal kernels, resolved at runtime.
  final File metallib;
}

MlxPaths? _cached;
MlxNativeArtifactSelection? _cachedSelection;
MlxNativeArtifactAuthority? _authority;
bool _resolutionStarted = false;

/// Origin of the native artifact directory selected for this isolate.
enum MlxNativeArtifactSource {
  configuredBundle,
  environment,
  userCache,
  repository,
  homebrew,
}

/// Native artifact directory selected without opening its dynamic libraries.
final class MlxNativeArtifactSelection {
  const MlxNativeArtifactSelection({
    required this.directory,
    required this.source,
    required this.inspection,
  });

  /// Complete directory from which every runtime artifact will be loaded.
  final Directory directory;

  /// Why [directory] was selected.
  final MlxNativeArtifactSource source;

  /// Validation result captured at selection time.
  final MlxNativeArtifactInspection inspection;
}

/// Installs the application-owned bundle authority for this isolate.
///
/// This must be called exactly once and before [resolveMlxNativeArtifacts] or
/// any native-backed MLX API. Resolution permanently freezes the authority,
/// including when resolution fails, so a host cannot silently change native
/// code after initialization has begun.
void configureMlxNativeArtifacts(MlxNativeArtifactAuthority authority) {
  if (_resolutionStarted) {
    throw StateError(
      'MLX native artifacts have already been resolved; configuration must '
      'happen before the first native-backed MLX API.',
    );
  }
  if (_authority != null) {
    throw StateError('MLX native artifact authority is already configured.');
  }

  if (authority.mode == MlxNativeArtifactMode.bundleExclusive) {
    inspectMlxNativeArtifactDirectory(
      authority.directory,
    ).requireValid(description: 'Exclusive MLX native artifact bundle');
  }
  _authority = authority;
}

/// Whether [dir] holds the `libmlxc.dylib` we load from.
bool _hasLib(Directory dir) => File('${dir.path}/$_libmlxcName').existsSync();

/// Pure search-order resolution: returns the first candidate directory that
/// contains `libmlxc.dylib`, or `null` if none do.
///
/// Factored out of [resolveMlxNativeArtifacts] so the ordering can be tested
/// against fake directories without a real native build. [attempted] (when
/// supplied) is populated with every candidate path considered, in order, for
/// diagnostics.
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
  return _resolveFallbackCandidate(
    env: env,
    current: current,
    hasLib: hasLib,
    attempted: attempted,
  )?.directory;
}

typedef _FallbackCandidate = ({
  Directory directory,
  MlxNativeArtifactSource source,
});

_FallbackCandidate? _resolveFallbackCandidate({
  required Map<String, String> env,
  required Directory current,
  bool Function(Directory) hasLib = _hasLib,
  List<String>? attempted,
}) {
  final envLib = env['MLX_C_LIB'];
  if (envLib != null && envLib.isNotEmpty) {
    final directory = File(envLib).parent;
    attempted?.add('${directory.path}  (from MLX_C_LIB=$envLib)');
    if (hasLib(directory)) {
      return (
        directory: directory,
        source: MlxNativeArtifactSource.environment,
      );
    }
  }

  final cache = mlxUserCacheDir(env);
  attempted?.add('${cache.path}  (mlx:setup cache)');
  if (hasLib(cache)) {
    return (directory: cache, source: MlxNativeArtifactSource.userCache);
  }

  var directory = current.absolute;
  while (true) {
    for (final relative in const ['native/lib', 'packages/mlx/native/lib']) {
      final candidate = Directory('${directory.path}/$relative');
      attempted?.add(candidate.path);
      if (hasLib(candidate)) {
        return (
          directory: candidate,
          source: MlxNativeArtifactSource.repository,
        );
      }
    }
    final parent = directory.parent;
    if (parent.path == directory.path) break;
    directory = parent;
  }

  final homebrew = Directory('/opt/homebrew/lib');
  attempted?.add(homebrew.path);
  if (hasLib(homebrew)) {
    return (directory: homebrew, source: MlxNativeArtifactSource.homebrew);
  }
  return null;
}

/// Resolves the native artifact directory, synchronously.
///
/// This is intentionally synchronous. A fully robust package-URI resolution
/// (`Isolate.resolvePackageUri`) is async and does not work under `dart test`;
/// the setup command uses it at build time, and the resulting user cache (2) is
/// what makes consumption from the pub cache work at load time.
MlxPaths resolveMlxPaths() =>
    _cached ??= MlxPaths(resolveMlxNativeArtifacts().directory);

/// Resolves and validates the native artifact directory without opening code.
///
/// Calling this freezes any authority installed by
/// [configureMlxNativeArtifacts]. The returned selection is cached for the
/// lifetime of the isolate.
MlxNativeArtifactSelection resolveMlxNativeArtifacts() {
  _resolutionStarted = true;
  return _cachedSelection ??= selectMlxNativeArtifacts(
    authority: _authority,
    env: Platform.environment,
    current: Directory.current,
  );
}

/// Pure selection seam used by loader tests.
///
/// A configured bundle is always considered atomically. Preferred mode skips
/// an invalid bundle and retains the established developer lookup order;
/// exclusive mode rejects it without consulting any fallback.
MlxNativeArtifactSelection selectMlxNativeArtifacts({
  required MlxNativeArtifactAuthority? authority,
  required Map<String, String> env,
  required Directory current,
  List<String>? attempted,
}) {
  final localAttempts = attempted ?? <String>[];
  if (authority != null) {
    final bundleInspection = inspectMlxNativeArtifactDirectory(
      authority.directory,
    );
    localAttempts.add(
      '${authority.directory.path}  (configured bundle: '
      '${bundleInspection.isValid ? 'ready' : bundleInspection.errors.join('; ')})',
    );
    if (bundleInspection.isValid) {
      return MlxNativeArtifactSelection(
        directory: authority.directory,
        source: MlxNativeArtifactSource.configuredBundle,
        inspection: bundleInspection,
      );
    }
    if (authority.mode == MlxNativeArtifactMode.bundleExclusive) {
      bundleInspection.requireValid(
        description: 'Exclusive MLX native artifact bundle',
      );
    }
  }

  final fallback = _resolveFallbackCandidate(
    env: env,
    current: current,
    attempted: localAttempts,
  );
  if (fallback == null) {
    throw StateError(
      'Could not locate $_libmlxcName in any known location.\n'
      'Run `$_setupCommand` to provision the native artifacts.\n'
      'Tried:\n'
      '  ${localAttempts.join('\n  ')}',
    );
  }

  final inspection = inspectMlxNativeArtifactDirectory(
    fallback.directory,
    requireManifest: false,
    requireContainedArtifacts: false,
  );
  inspection.requireValid(description: 'Selected MLX native artifact set');
  return MlxNativeArtifactSelection(
    directory: fallback.directory,
    source: fallback.source,
    inspection: inspection,
  );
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
