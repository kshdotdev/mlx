/// On-device speech models for MLX on Apple Silicon: Parakeet-TDT and Whisper
/// speech-to-text and PocketTTS text-to-speech.
///
/// This barrel is the package's public API: the [STT] / [TTS] loaders with their
/// model / output / parameter types, host-side audio I/O (WAV + resampling), the
/// Hugging Face model-management helpers, and transcript-eval utilities.
///
/// The model internals — the DSP front-end, the Conformer / NeMo / Whisper /
/// PocketTTS layers, tokenizers, config parsing, the Mimi codec, and hub file
/// lists — are library-private. Import them from `package:mlx_audio/src/...`
/// only if you are extending the package (as the tests and CLIs do).
library;

// Re-exported from package:mlx for the loaders' `computeDtype` parameter.
export 'package:mlx/mlx.dart' show DType;

// Shared STT generation types (generation.dart).
export 'src/core/generation.dart'
    show
        AlignedToken,
        GenerationCancellation,
        GenerationCancellationController,
        GenerationCancellationToken,
        GenerationCancelledException,
        GenerationProgress,
        GenerationStage,
        SttGenerateParameters,
        SttOutput,
        TranscriptionSegment;

// Host-side audio I/O (audio_io.dart).
export 'src/core/audio_io.dart'
    show AudioData, loadAudio, loadAudioMono16k, resample, writeWavFloat32;

// Hugging Face model management (core/hf_hub.dart).
export 'src/core/hf_hub.dart'
    show
        HubProgress,
        HubException,
        HubIntegrityException,
        PinnedFile,
        PinnedRepo,
        resolveOrDownloadModel;

// The pinned Smart Turn v3.2 weights manifest (turn/smart_turn_weights.dart).
export 'src/turn/smart_turn_weights.dart' show kSmartTurnWeights;

// Turn detection: the Smart Turn v3.2 endpoint classifier, its loader, and the
// config it parses (turn/smart_turn_model.dart, turn/smart_turn_config.dart).
export 'src/turn/smart_turn_config.dart'
    show SmartTurnConfig, SmartTurnEncoderConfig, SmartTurnProcessorConfig;
export 'src/turn/smart_turn_model.dart'
    show
        SmartTurn,
        SmartTurnEndpointOutput,
        SmartTurnModel,
        kSmartTurnGpuCacheLimitBytes,
        kSmartTurnWarmupSeconds;

// Transcript-comparison helpers for parity checks (core/text_metrics.dart).
export 'src/core/text_metrics.dart' show normalizeTranscript, wordErrorRate;

// Speech-to-text: the loader, the model interface, and the concrete families a
// caller may type-check against (`is WhisperModel` / `is ParakeetTdtModel`).
export 'src/stt/stt.dart' show STT;
export 'src/stt/stt_model.dart' show SttModel;
export 'src/stt/parakeet/parakeet_model.dart' show ParakeetTdtModel;
export 'src/stt/whisper/whisper_model.dart' show WhisperModel;

// Text-to-speech: the loader, the model interface, and its params/output.
export 'src/tts/tts.dart' show TTS;
export 'src/tts/tts_model.dart'
    show TtsAudioChunk, TtsModel, TtsOutput, TtsGenerateParameters;

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.2.1';
