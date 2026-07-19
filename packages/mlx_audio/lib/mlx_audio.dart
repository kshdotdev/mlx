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

// DSP / log-mel front-end (dsp.dart).
export 'src/core/dsp.dart'
    show
        MelScale,
        MelNorm,
        PadMode,
        MagnitudeMode,
        hanningWindow,
        hammingWindow,
        blackmanWindow,
        bartlettWindow,
        melFilters,
        stft,
        logMelSpectrogram;

// Host-side audio I/O (audio_io.dart).
export 'src/core/audio_io.dart'
    show
        AudioData,
        loadAudio,
        resample,
        loadAudioMono16k,
        writeWavFloat32,
        encodeWavFloat32;

// Mimi neural audio codec (codecs/mimi) — PocketTTS streaming decode.
export 'src/codecs/mimi/mimi.dart';

// Hugging Face snapshot downloader (core/hf_hub.dart).
export 'src/core/hf_hub.dart'
    show HubProgress, HubException, resolveOrDownloadModel, kDefaultHubHost;

// Text comparison helpers for transcript parity (core/text_metrics.dart).
export 'src/core/text_metrics.dart' show normalizeTranscript, wordErrorRate;

// Public STT loader + model interface (stt/).
export 'src/stt/stt.dart' show STT, kSupportedModelRepo;
export 'src/stt/stt_model.dart' show SttModel;

// Parakeet config parsing (stt/parakeet/parakeet_config.dart).
export 'src/stt/parakeet/parakeet_config.dart'
    show
        ParakeetVariant,
        ParakeetConfigException,
        PreprocessConfig,
        EncoderConfig,
        PredictNetworkConfig,
        JointNetworkConfig,
        PredictConfig,
        JointConfig,
        GreedyConfig,
        TdtDecodingConfig,
        ParakeetVariantResolver,
        ParakeetTdtConfig,
        scrubConfigJson;

// Parakeet encoder modules (stt/parakeet/).
export 'src/stt/parakeet/nemo_attention.dart'
    show relShift, RelPositionMultiHeadAttention, NemoRelPositionalEncoding;
export 'src/stt/parakeet/parakeet_conformer.dart'
    show
        ConformerFeedForward,
        ConformerConvolution,
        ConformerBlock,
        ConformerSubsampling,
        ConformerEncoder;
export 'src/stt/parakeet/parakeet_audio.dart' show parakeetLogMel;
export 'src/stt/parakeet/nemo_layers.dart'
    show StackedLstm, RnntPrediction, PredictNetwork, JointNetwork;
export 'src/stt/parakeet/nemo_decoding.dart' show TdtReductionResult, tdtStep;
export 'src/stt/parakeet/nemo_alignment.dart'
    show
        NemoAlignedToken,
        NemoAlignedSentence,
        NemoAlignedResult,
        NemoAlignmentError,
        NemoAlignment;
export 'src/stt/parakeet/parakeet_tokenizer.dart' show ParakeetTokenizer;
export 'src/stt/parakeet/parakeet_model.dart'
    show ParakeetTdtModel, EncodeResult;

// Whisper config + model (stt/whisper/).
export 'src/stt/whisper/whisper_config.dart'
    show WhisperConfig, WhisperGenerationConfig, WhisperAudioConfig;
export 'src/stt/whisper/whisper_model.dart'
    show WhisperModel, WhisperWeightFormat;
export 'src/stt/whisper/whisper_fallback.dart'
    show
        downloadWhisperTokenizer,
        whisperTokenizerRepoForVocab,
        kWhisperTokenizerFiles;

// Public TTS surface (tts/). Deliberately minimal — only the loader, the model
// interface, its params/output, and the WAV writer (already exported above).
// The PocketTTS internals (model, tokenizer, transformer, config, …) stay
// unexported (pre-publish backlog), so the barrel does not grow with internals.
export 'src/tts/tts.dart' show TTS;
export 'src/tts/tts_model.dart'
    show TtsModel, TtsOutput, TtsGenerateParameters;

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.1.0';
