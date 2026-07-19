# Publishing `mlx` and `mlx_audio`

This monorepo publishes two packages to pub.dev:

- **`mlx`** (`packages/mlx`) — the MLX bindings + neural-network layer.
- **`mlx_audio`** (`packages/mlx_audio`) — the speech models, which depend on
  `mlx`.

## Dependency & workspace resolution

`packages/mlx_audio/pubspec.yaml` declares a **hosted** constraint on its
sibling:

```yaml
dependencies:
  mlx: ^0.1.0
```

During local development this does **not** hit pub.dev. Both packages are members
of the Dart **workspace** (each has `resolution: workspace`, and the root
`pubspec.yaml` lists them under `workspace:`). pub resolves `mlx` to the sibling
`packages/mlx` member because its version satisfies the constraint — verified
with `dart pub get`, which succeeds even though `mlx` is not yet on pub.dev:

```
$ dart pub deps --style=compact --no-dev   # from packages/mlx_audio
mlx_audio 0.1.0
dependencies:
- mlx 0.1.0 [ffi]      # <- the workspace sibling, not a pub.dev download
```

No `dependency_overrides` and no `path:` dependency are needed — the workspace
handles the local link, and the hosted constraint is what consumers resolve from
pub.dev after publishing.

## Publish order — `mlx` first (required)

`mlx_audio`'s `mlx: ^0.1.0` constraint can only resolve for external consumers
once `mlx` is live on pub.dev. **Publish `mlx` first, wait for it to index, then
publish `mlx_audio`.** Publishing `mlx_audio` first would produce a package no
one can resolve.

## Steps

1. Confirm the tree is clean and green:
   ```sh
   make analyze          # dart analyze — no issues
   make test             # both suites
   ```
2. Bump versions (see policy below) in both `pubspec.yaml` files and add matching
   `CHANGELOG.md` entries.
3. Publish `mlx`:
   ```sh
   cd packages/mlx
   dart pub publish
   ```
4. **Wait for pub.dev to index `mlx`** — the version's page and search entry must
   be live (usually a few minutes) before the next step can resolve it.
5. Publish `mlx_audio`:
   ```sh
   cd packages/mlx_audio
   dart pub publish
   ```

## Version-bump policy (pre-1.0)

While both packages are `0.y.z`, bump them in **lockstep minor** steps: release
`mlx` and `mlx_audio` together at the same `0.(y+1).0`.

Because caret ranges treat `0.x` specially — `^0.1.0` means `>=0.1.0 <0.2.0` —
each minor bump of `mlx` also requires bumping the constraint in
`packages/mlx_audio/pubspec.yaml`:

```yaml
# when mlx goes 0.1.0 -> 0.2.0:
dependencies:
  mlx: ^0.2.0
```

Patch releases (`0.y.z` -> `0.y.(z+1)`) may be made independently for fixes that
do not cross the package boundary; a patch bump of `mlx` stays within
`mlx_audio`'s existing `^0.y.0` constraint, so no constraint edit is needed.

## Consumer setup (the native-library story)

The published packages contain **no** native binaries — `native/lib/` (the
dylibs plus the ~100 MB `mlx.metallib`) is gitignored and never shipped. What
ships is the FFI **shim source** (`packages/mlx/native/shim/`). Consumers run:

```sh
dart pub add mlx          # or: dart pub add mlx_audio (mlx comes transitively)
dart run mlx:setup
```

`dart run mlx:setup` (`packages/mlx/bin/setup.dart`) resolves its own package
root, clones + builds the pinned `mlx-c` tag, compiles the bundled shim, and
installs everything into `~/Library/Caches/mlx-dart/<tag>/` (override the base
with `MLX_DART_CACHE`). The loader (`lib/src/ffi/library.dart`) searches that
cache directory, so consumption from the pub cache works with **no environment
variables**. The pin is single-sourced in
`packages/mlx/lib/src/ffi/native_version.dart` (`mlxcTag`), shared by the setup
command, the repo-dev `tools/build_mlx_c.sh`, and the L0 drift test.

> **Maintainer note (native/shim iteration):** the loader prefers the user cache
> (`~/Library/Caches/mlx-dart/<tag>`) over the repo's `native/lib/`, so a stale
> cache can silently shadow a fresh repo build. When iterating on `native/shim`,
> either clear the user cache or set `MLX_C_LIB` to the repo build's
> `libmlxc.dylib` to force the repo artifacts.

## Package-size hygiene

Each package ships a `.pubignore` that drops dev-only fixtures from installs
(`test/` in both — the `mlx_audio` fixtures alone are ~25 MB; plus `mlx`'s
`ffigen.yaml`). This affects publishing only; `dart test` still runs the full
suites locally. `bin/`, `example/`, `native/shim/`, and `doc/PORT_NOTES.md`
remain shipped. Result: both packages publish as tiny source archives (well
under 1 MB each).

## Pre-publish validation — the dry-run gate

`dart pub publish --dry-run` is the gate; run it for **both** packages and
require **zero warnings** before publishing:

```sh
cd packages/mlx       && dart pub publish --dry-run
cd packages/mlx_audio && dart pub publish --dry-run
```

Note on the `mlx_audio` → `mlx` dependency: because both are workspace members,
the dry-run resolves `mlx: ^0.1.0` to the local sibling and reports it clean.
The requirement that **`mlx` be published first** (so external consumers can
resolve that constraint) is enforced server-side, not by the dry-run — hence the
publish order above.
