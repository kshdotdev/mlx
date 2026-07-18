# mlx-audio-dart

A pure-Dart port of [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio),
running MLX models on Apple Silicon through Dart FFI bindings to
[mlx-c](https://github.com/ml-explore/mlx-c). Milestone 1 targets Parakeet
speech-to-text (STT).

The monorepo holds `packages/mlx` (FFI bindings to mlx-c) and
`packages/mlx_audio` (audio models).

## Setup

```sh
make setup
```

This builds the native mlx-c libraries and resolves Dart dependencies.

## Status

Early development — not yet usable.
