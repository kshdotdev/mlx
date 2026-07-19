/// Single source of truth for the pinned native toolchain.
///
/// Three places must agree on which `mlx-c` release backs the bindings:
///   * `bin/setup.dart` — clones and builds this tag into the user cache;
///   * `tools/build_mlx_c.sh` — the repo-dev build (greps [mlxcTag] out of this
///     file so the pin lives in exactly one place);
///   * `test/smoke_test.dart` — the L0 drift tripwire.
///
/// Keep the literal on the [mlxcTag] line simple (`const String mlxcTag =
/// '...';`) — the shell build parses it with a regex.
library;

import 'dart:io';

/// The pinned `ml-explore/mlx-c` git tag the native artifacts are built from.
const String mlxcTag = 'v0.6.0';

/// Expected `major.minor` of the MLX core vendored by [mlxcTag].
///
/// `mlx-c v0.6.0` vendors MLX core `0.31.x`. The L0 drift test asserts
/// `mlxVersion()` starts with this; bump it only when [mlxcTag] is bumped
/// deliberately.
const String expectedMlxVersionPrefix = '0.31';

/// The user-level cache directory that `dart run mlx:setup` provisions and the
/// loader searches, for the currently pinned [mlxcTag].
///
/// Layout: `<base>/<mlxcTag>/` holds the dylibs, `mlx.metallib`, and the
/// `.mlx_c_version` manifest. `<base>` defaults to the macOS-conventional
/// `~/Library/Caches/mlx-dart` and is overridable via `MLX_DART_CACHE` (an
/// absolute path to the base, the tag is always appended).
///
/// Pure in [env] so the setup command and the loader compute an identical path
/// and a unit test can pin `HOME` / `MLX_DART_CACHE` deterministically.
Directory mlxUserCacheDir(Map<String, String> env) {
  final override = env['MLX_DART_CACHE'];
  final base = (override != null && override.isNotEmpty)
      ? override
      : '${env['HOME'] ?? ''}/Library/Caches/mlx-dart';
  return Directory('$base/$mlxcTag');
}
