# mlx

Dart bindings for [Apple's MLX](https://github.com/ml-explore/mlx) array
framework on Apple Silicon, via FFI to
[mlx-c](https://github.com/ml-explore/mlx-c).

Provides the `MlxArray` tensor type with a `DType` system and lazy `eval`; the
ops surface (elementwise math, `matmul`, reductions, FFT, channels-last
convolutions, group-wise quantization); keyed random sampling; safetensors I/O;
and an MLXNN-style neural-network layer (`Module`, linear / conv / embedding /
norm / RNN layers, KV-cache) whose parameter names match MLX-converted
checkpoints 1:1.

> **Platform:** macOS on Apple Silicon only. Requires the native `mlx-c`
> libraries — see the [monorepo README](https://github.com/kshdotdev/mlx) for
> the native build.

## Usage

```dart
import 'package:mlx/mlx.dart';

void main() {
  final a = MlxArray.fromList(<double>[1, 2, 3, 4], <int>[2, 2]);
  final b = ones(<int>[2, 2]);
  final c = matmul(a, b);
  eval(<MlxArray>[c]); // MLX is lazy — force evaluation before reading.
  print(c);
}
```

See [`example/example.dart`](example/example.dart) for a runnable version.
