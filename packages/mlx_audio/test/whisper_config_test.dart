import 'package:mlx_audio/src/stt/whisper/whisper_config.dart';
import 'package:test/test.dart';

void main() {
  group('WhisperConfig defaults (openai/whisper-tiny)', () {
    // Port of WhisperTests.configDefaultsMatchOpenAIWhisperTiny.
    test('default construction matches whisper-tiny', () {
      const c = WhisperConfig();
      expect(c.modelType, 'whisper');
      expect(c.dModel, 384);
      expect(c.encoderLayers, 4);
      expect(c.decoderLayers, 4);
      expect(c.numMelBins, 80);
      expect(c.maxSourcePositions, 1500);
      expect(c.maxTargetPositions, 448);
      expect(c.decoderStartTokenId, 50258);
      // Full default surface (Swift init defaults).
      expect(c.vocabSize, 51865);
      expect(c.encoderAttentionHeads, 6);
      expect(c.decoderAttentionHeads, 6);
      expect(c.encoderFfnDim, 1536);
      expect(c.decoderFfnDim, 1536);
      expect(c.bosTokenId, 50257);
      expect(c.eosTokenId, 50257);
      expect(c.padTokenId, 50257);
      expect(c.scaleEmbedding, isFalse);
    });
  });

  group('WhisperConfig.fromJson HuggingFace transformers layout', () {
    // Port of WhisperTests.configDecodingMatchesHuggingFaceLayout (turbo shape).
    test('decodes the turbo shape', () {
      const json = '''
      {
        "model_type": "whisper",
        "vocab_size": 51866,
        "num_mel_bins": 128,
        "d_model": 1280,
        "encoder_layers": 32,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "max_source_positions": 1500,
        "decoder_layers": 4,
        "decoder_attention_heads": 20,
        "decoder_ffn_dim": 5120,
        "max_target_positions": 448,
        "decoder_start_token_id": 50258,
        "eos_token_id": 50257,
        "pad_token_id": 50257,
        "bos_token_id": 50257
      }
      ''';
      final cfg = WhisperConfig.fromJsonString(json);
      expect(cfg.vocabSize, 51866);
      expect(cfg.numMelBins, 128);
      expect(cfg.dModel, 1280);
      expect(cfg.encoderLayers, 32);
      expect(cfg.decoderLayers, 4);
      expect(cfg.encoderFfnDim, 5120);
      expect(cfg.decoderFfnDim, 5120);
      expect(cfg.encoderAttentionHeads, 20);
      expect(cfg.decoderAttentionHeads, 20);
    });
  });

  group('WhisperConfig.fromJson OpenAI / mlx-whisper layout', () {
    test('resolves n_* keys and computes ffn = 4 * dModel', () {
      const json = '''
      {
        "n_vocab": 51865,
        "n_mels": 80,
        "n_audio_state": 512,
        "n_audio_head": 8,
        "n_audio_layer": 6,
        "n_audio_ctx": 1500,
        "n_text_state": 512,
        "n_text_head": 8,
        "n_text_layer": 6,
        "n_text_ctx": 448
      }
      ''';
      final cfg = WhisperConfig.fromJsonString(json);
      expect(cfg.vocabSize, 51865);
      expect(cfg.numMelBins, 80);
      expect(cfg.dModel, 512);
      expect(cfg.encoderLayers, 6);
      expect(cfg.encoderAttentionHeads, 8);
      // encoder_ffn_dim absent -> 4 * dModel.
      expect(cfg.encoderFfnDim, 4 * 512);
      expect(cfg.decoderFfnDim, 4 * 512);
      expect(cfg.maxSourcePositions, 1500);
      expect(cfg.maxTargetPositions, 448);
      // Token defaults still fall back.
      expect(cfg.decoderStartTokenId, 50258);
      expect(cfg.eosTokenId, 50257);
    });

    test('dModel falls back n_audio_state -> n_text_state', () {
      const json = '{"n_text_state": 768}';
      final cfg = WhisperConfig.fromJsonString(json);
      expect(cfg.dModel, 768);
    });

    test('empty json yields all defaults', () {
      final cfg = WhisperConfig.fromJsonString('{}');
      expect(cfg.vocabSize, 51865);
      expect(cfg.dModel, 384);
      expect(cfg.encoderFfnDim, 4 * 384);
    });
  });

  group('WhisperConfig quantization block (OUR EXTENSION)', () {
    test('parses the compact mlx-whisper block (no mode -> affine default)', () {
      // The real mlx-community/whisper-tiny-mlx-4bit config.json shape.
      final cfg = WhisperConfig.fromJson(const <String, Object?>{
        'model_type': 'whisper',
        'n_vocab': 51865,
        'n_text_state': 384,
        'quantization': <String, Object?>{'bits': 4, 'group_size': 64},
      });
      expect(cfg.isQuantized, isTrue);
      final q = cfg.quantization!.resolveFor('any.layer')!;
      expect(q.groupSize, 64);
      expect(q.bits, 4);
      expect(q.mode, 'affine');
    });

    test('accepts the quantization_config alias (8-bit)', () {
      final cfg = WhisperConfig.fromJson(const <String, Object?>{
        'model_type': 'whisper',
        'quantization_config': <String, Object?>{'bits': 8, 'group_size': 32},
      });
      expect(cfg.isQuantized, isTrue);
      expect(cfg.quantization!.resolveFor('x')!.bits, 8);
    });

    test('a plain config is not quantized', () {
      final cfg = WhisperConfig.fromJson(const <String, Object?>{
        'model_type': 'whisper',
        'n_vocab': 51865,
      });
      expect(cfg.isQuantized, isFalse);
      expect(cfg.quantization, isNull);
    });
  });

  group('WhisperGenerationConfig.fromJson', () {
    test('parses whisper-tiny generation_config fields', () {
      const json = '''
      {
        "is_multilingual": true,
        "decoder_start_token_id": 50258,
        "eos_token_id": 50257,
        "no_timestamps_token_id": 50363,
        "prev_sot_token_id": 50361,
        "lang_to_id": {"<|en|>": 50259, "<|de|>": 50261},
        "task_to_id": {"transcribe": 50359, "translate": 50358}
      }
      ''';
      final gc = WhisperGenerationConfig.fromJsonString(json);
      expect(gc.isMultilingual, isTrue);
      expect(gc.decoderStartTokenId, 50258);
      expect(gc.eosTokenId, 50257);
      expect(gc.noTimestampsTokenId, 50363);
      expect(gc.prevSotTokenId, 50361);
      expect(gc.langToId?['<|en|>'], 50259);
      expect(gc.taskToId?['transcribe'], 50359);
      expect(gc.taskToId?['translate'], 50358);
    });

    test('all fields optional (empty json)', () {
      final gc = WhisperGenerationConfig.fromJsonString('{}');
      expect(gc.isMultilingual, isNull);
      expect(gc.langToId, isNull);
      expect(gc.taskToId, isNull);
      expect(gc.noTimestampsTokenId, isNull);
    });
  });
}
