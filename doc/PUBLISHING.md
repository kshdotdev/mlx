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

## Pre-publish validation (owned by P2)

`dart pub publish --dry-run` is the gate that validates the package contents,
including the **native-library story for pub consumers** (how the `mlx-c`
binaries reach someone who runs `dart pub add mlx`). That work and the dry-run
belong to **task P2** — do not run `dart pub publish` (not even `--dry-run`)
until P2 lands.
