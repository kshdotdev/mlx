/// `SmartTurnConfig.swift` transcription guard.
///
/// The Swift decoder is all `decodeIfPresent(...) ?? default`, so the DEFAULTS
/// are as much a part of the contract as the parsing: a checkpoint whose
/// `config.json` omits a key must still produce the architecture the weights
/// were converted for. These tests pin both.
library;

import 'package:mlx_audio/src/turn/smart_turn_config.dart';
import 'package:test/test.dart';

void main() {
  test('encoder defaults match SmartTurnEncoderConfig.swift', () {
    const c = SmartTurnEncoderConfig();
    expect(c.modelType, 'smart_turn_encoder');
    expect(c.numMelBins, 80);
    expect(c.maxSourcePositions, 400);
    expect(c.dModel, 384);
    expect(c.encoderAttentionHeads, 6);
    expect(c.encoderLayers, 4);
    expect(c.encoderFfnDim, 1536);
    expect(c.kProjBias, isFalse);
    // 384 / 6 == 64 head dim; a mismatch would silently reshape attention.
    expect(c.dModel % c.encoderAttentionHeads, 0);
  });

  test('processor defaults match SmartTurnProcessorConfig.swift', () {
    const p = SmartTurnProcessorConfig();
    expect(p.samplingRate, 16000);
    expect(p.maxAudioSeconds, 8);
    expect(p.nFft, 400);
    expect(p.hopLength, 160);
    expect(p.nMels, 80);
    expect(p.normalizeAudio, isTrue);
    expect(p.threshold, 0.5);
    expect(p.maxSamples, 128000);
    expect(p.targetFrames, 800);
  });

  test('an empty config.json yields the full default architecture', () {
    final c = SmartTurnConfig.parse('{}');
    expect(c.modelType, 'smart_turn');
    expect(c.architecture, 'smart_turn');
    expect(c.dtype, 'float32');
    expect(c.sampleRate, 16000);
    expect(c.maxAudioSeconds, 8);
    expect(c.threshold, 0.5);
    expect(c.encoderConfig.dModel, 384);
    expect(c.processorConfig.nMels, 80);
  });

  test('nested blocks are parsed with snake_case keys', () {
    final c = SmartTurnConfig.parse('''
{
  "model_type": "smart_turn",
  "architecture": "smart_turn",
  "dtype": "float16",
  "sample_rate": 16000,
  "max_audio_seconds": 8,
  "threshold": 0.7,
  "encoder_config": {
    "model_type": "smart_turn_encoder",
    "num_mel_bins": 80,
    "max_source_positions": 400,
    "d_model": 384,
    "encoder_attention_heads": 6,
    "encoder_layers": 4,
    "encoder_ffn_dim": 1536,
    "k_proj_bias": true
  },
  "processor_config": {
    "sampling_rate": 16000,
    "max_audio_seconds": 8,
    "n_fft": 400,
    "hop_length": 160,
    "n_mels": 80,
    "normalize_audio": false,
    "threshold": 0.7
  }
}
''');
    expect(c.dtype, 'float16');
    expect(c.threshold, 0.7);
    expect(c.encoderConfig.kProjBias, isTrue);
    expect(c.processorConfig.normalizeAudio, isFalse);
    expect(c.processorConfig.threshold, 0.7);
  });

  test('a missing processor_config is synthesized from the flat keys', () {
    // SmartTurnConfig.swift:176-185 — sampling rate, window and threshold come
    // from the flat compatibility keys, nMels from the encoder.
    final c = SmartTurnConfig.parse('''
{
  "sample_rate": 8000,
  "max_audio_seconds": 4,
  "threshold": 0.25,
  "encoder_config": {"num_mel_bins": 64}
}
''');
    expect(c.processorConfig.samplingRate, 8000);
    expect(c.processorConfig.maxAudioSeconds, 4);
    expect(c.processorConfig.nMels, 64);
    expect(c.processorConfig.threshold, 0.25);
    // Not seeded from the flat keys — these keep their own defaults.
    expect(c.processorConfig.nFft, 400);
    expect(c.processorConfig.hopLength, 160);
    expect(c.processorConfig.normalizeAudio, isTrue);
    expect(c.processorConfig.maxSamples, 32000);
    expect(c.processorConfig.targetFrames, 200);
  });

  test('a present processor_config wins over the flat keys', () {
    final c = SmartTurnConfig.parse('''
{
  "sample_rate": 8000,
  "threshold": 0.25,
  "processor_config": {"sampling_rate": 16000}
}
''');
    expect(c.sampleRate, 8000);
    expect(c.processorConfig.samplingRate, 16000);
    // The nested block's own default, NOT the flat 0.25.
    expect(c.processorConfig.threshold, 0.5);
  });

  test('a non-object nested block falls back instead of throwing', () {
    final c = SmartTurnConfig.parse('{"encoder_config": null}');
    expect(c.encoderConfig.dModel, 384);
  });
}
