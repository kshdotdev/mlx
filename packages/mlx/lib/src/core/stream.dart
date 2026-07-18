import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';

/// A thin wrapper over an mlx-c `mlx_stream` (a by-value `{void* ctx}` struct).
///
/// Streams live for the whole process, so no finalizer is attached; the two
/// default streams are created once and cached.
class MlxStream {
  MlxStream(this.native);

  /// The underlying by-value mlx-c stream struct.
  final mlx_stream native;
}

MlxStream? _defaultGpu;
MlxStream? _defaultCpu;

/// The default GPU stream, created lazily and cached. This is the stream all
/// ops use unless told otherwise.
MlxStream get defaultStream => _defaultGpu ??= MlxStream(
      b.mlx_default_gpu_stream_new(),
    );

/// The default CPU stream, created lazily and cached.
MlxStream get defaultCpuStream => _defaultCpu ??= MlxStream(
      b.mlx_default_cpu_stream_new(),
    );
