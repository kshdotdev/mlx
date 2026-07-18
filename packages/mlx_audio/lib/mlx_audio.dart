/// Audio models for MLX on Apple Silicon, starting with Parakeet STT.
///
/// This barrel exposes the shared STT generation types, the DSP / log-mel
/// front-end, and host-side audio I/O (WAV loading + resampling). Model
/// implementations build on these in later phases.
library;

// Shared STT generation types (generation.dart).
export 'src/core/generation.dart'
    show
        SttGenerateParameters,
        SttOutput,
        TranscriptionSegment,
        AlignedToken;

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.1.0';
