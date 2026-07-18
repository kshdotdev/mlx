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
    show AudioData, loadAudio, resample, loadAudioMono16k;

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

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.1.0';
