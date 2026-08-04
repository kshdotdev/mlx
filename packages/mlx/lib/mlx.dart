/// Dart FFI bindings to [mlx-c](https://github.com/ml-explore/mlx-c) for
/// running MLX on Apple Silicon.
///
/// This barrel exposes the core, hand-written API. The generated low-level
/// bindings (`src/ffi/mlx_bindings.dart`) and the loader are intentionally not
/// exported.
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'src/core/exceptions.dart';
import 'src/ffi/bindings.dart';
import 'src/ffi/mlx_bindings.dart';

export 'src/core/array.dart' show MlxArray;
export 'src/core/dtype.dart' show DType;
export 'src/core/eval.dart' show eval;
export 'src/core/exceptions.dart' show MlxException;
export 'src/core/memory.dart'
    show clearCache, peakMemoryBytes, resetPeakMemory, setCacheLimit;
export 'src/core/stream.dart' show MlxStream, defaultStream, defaultCpuStream;
export 'src/ffi/library.dart'
    show
        MlxNativeArtifactSelection,
        MlxNativeArtifactSource,
        configureMlxNativeArtifacts,
        resolveMlxNativeArtifacts;
export 'src/ffi/native_artifacts.dart'
    show
        MlxNativeArtifactAuthority,
        MlxNativeArtifactInspection,
        MlxNativeArtifactManifest,
        MlxNativeArtifactMode,
        inspectMlxNativeArtifactDirectory,
        mlxNativeArtifactManifestName,
        mlxNativeRuntimeArtifactNames;

// Fast fused kernels (fast.h).
export 'src/fast/fast.dart'
    show scaledDotProductAttention, fastLayerNorm, fastRmsNorm, rope;

// Real-input FFT (fft.h).
export 'src/fft/fft.dart' show rfft, irfft;

// Random sampling (random.h).
export 'src/random/random.dart'
    show randomKey, categorical, randomSeed, randomNormal;

// Safetensors loading (io.h).
export 'src/io/safetensors.dart' show loadSafetensors;

// Neural-network layer (Module base + layers; see src/nn/nn.dart).
export 'src/nn/nn.dart';

// Array creation (creation.dart).
export 'src/ops/creation.dart'
    show zeros, ones, full, arange, linspace, eye, tiled, repeated;

// Channels-last convolutions (convolution.dart).
export 'src/ops/convolution.dart'
    show conv1d, conv2d, convTranspose1d, IntPair, asIntPair;

// Indexing / shape manipulation (indexing.dart).
export 'src/ops/indexing.dart'
    show
        concatenated,
        stacked,
        split,
        splitSections,
        padded,
        take,
        takeAlong,
        broadcast,
        MlxArrayManipulation;

// Elementwise math, matmul, softmax family, operators (ops.dart).
export 'src/ops/ops.dart'
    show
        add,
        subtract,
        multiply,
        divide,
        power,
        maximum,
        minimum,
        matmul,
        negative,
        abs,
        square,
        sqrt,
        rsqrt,
        exp,
        log,
        log10,
        floor,
        ceil,
        cos,
        sin,
        erf,
        sigmoid,
        tanh,
        real,
        imag,
        round,
        clip,
        softmax,
        logSumExp,
        logSoftmax,
        which,
        MlxArrayOperators;

// Group-wise affine quantization ops (quantization.dart).
export 'src/ops/quantization.dart'
    show quantize, dequantize, quantizedMatmul, QuantizeResult;

// Reductions and orderings (reduction.dart).
export 'src/ops/reduction.dart'
    show
        sum,
        mean,
        max,
        min,
        prod,
        variance,
        std,
        argMax,
        argMin,
        cumsum,
        sorted,
        argSort;

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.1.0';

/// Returns the MLX core version string (e.g. `0.31.1`).
String mlxVersion() {
  final strPtr = calloc<mlx_string>();
  try {
    strPtr.ref = b.mlx_string_new();
    check(b.mlx_version(strPtr), 'mlx_version');
    final data = b.mlx_string_data(strPtr.ref);
    return data == nullptr ? '' : data.cast<Utf8>().toDartString();
  } finally {
    b.mlx_string_free(strPtr.ref);
    calloc.free(strPtr);
  }
}
