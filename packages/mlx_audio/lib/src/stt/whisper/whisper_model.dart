/// Whisper model shell: dual-layout weight loading + greedy transcription.
///
/// Dart port of `WhisperModel.swift`. `fromDirectory` parses the config
/// (`WhisperConfig`), the optional `generation_config.json`
/// (`WhisperGenerationConfig`, passed EXPLICITLY into the tokenizer), merges
/// every `*.safetensors` shard, [detectFormat]s the checkpoint layout, funnels
/// BOTH layouts through [sanitize] into this port's HF-layout registered names,
/// strict-updates the module tree, and loads the tokenizer from the local dir.
///
/// [generate] runs the greedy transcription loop: encoder features → encoder →
/// empty KV caches → prompt prefill → per-step logits (tied-embedding vocab
/// projection) with the additive suppression masks → argmax / temperature
/// sampling → eot stop. Long audio is split into non-overlapping 30 s windows.
///
/// The decode-and-diff streaming path, `fromPretrained`, and the tokenizer
/// fallback DOWNLOAD are deliberately out of scope for this phase (W3): when a
/// checkpoint dir lacks `tokenizer.json` this throws a clear error naming the
/// `openai/whisper-*` fallback repos.
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../../core/generation.dart';
import '../stt_model.dart';
import 'whisper_audio.dart';
import 'whisper_config.dart';
import 'whisper_layers.dart';
import 'whisper_tokenizer.dart';

/// Source layout for a Whisper safetensors checkpoint.
enum WhisperWeightFormat {
  /// HuggingFace `transformers` layout (`openai/whisper-*`).
  huggingFace,

  /// OpenAI / mlx-whisper layout (`mlx-community/whisper-*`).
  mlxWhisper,
}

/// Mirrors HuggingFace's `WhisperModel` so safetensors prefixed
/// `model.encoder.*` / `model.decoder.*` load directly via a strict update.
class WhisperSubmodels extends Module {
  WhisperSubmodels(WhisperConfig config) {
    child('encoder', WhisperEncoder(config));
    child('decoder', WhisperDecoder(config));
  }

  WhisperEncoder get encoder => childOf('encoder')! as WhisperEncoder;
  WhisperDecoder get decoder => childOf('decoder')! as WhisperDecoder;
}

/// A loaded Whisper model. Construct via [fromDirectory]; for layer/decoder
/// tests, construct directly and call [update] with the [sanitize] output.
class WhisperModel extends Module implements SttModel {
  WhisperModel(this.config, {this.generationConfig}) {
    child('model', WhisperSubmodels(config));
  }

  final WhisperConfig config;
  final WhisperGenerationConfig? generationConfig;

  WhisperTokenizer? _tokenizer;

  WhisperSubmodels get _submodels => childOf('model')! as WhisperSubmodels;
  WhisperEncoder get encoder => _submodels.encoder;
  WhisperDecoder get decoder => _submodels.decoder;

  /// The front-end sample rate (Hz) [generate] expects (`SttModel`).
  @override
  int get sampleRate => WhisperAudioConfig.sampleRate;

  /// Default generation parameters (`WhisperModel.defaultGenerationParameters`).
  /// Language is caller-supplied only (no auto-detection — matches the Swift).
  SttGenerateParameters get defaultGenerationParameters => SttGenerateParameters(
        maxTokens: config.maxTargetPositions - 16,
        temperature: 0.0,
        topP: 1.0,
        topK: 0,
        verbose: false,
        language: null,
        chunkDuration: WhisperAudioConfig.chunkLengthSeconds.toDouble(),
        minChunkDuration: 0.1,
        repetitionPenalty: 1.0,
        repetitionContextSize: 32,
      );

  // --- Loading --------------------------------------------------------------

  /// Detects the checkpoint layout: any key containing `.blocks.` marks the
  /// mlx-whisper / OpenAI layout; otherwise HuggingFace.
  static WhisperWeightFormat detectFormat(Map<String, MlxArray> weights) {
    for (final key in weights.keys) {
      if (key.contains('.blocks.')) return WhisperWeightFormat.mlxWhisper;
    }
    return WhisperWeightFormat.huggingFace;
  }

  /// Funnels [weights] of either layout into this port's HF-layout registered
  /// names. Dropped source arrays (`proj_out`, `alignment_heads`, unmapped
  /// mlx-whisper keys) and superseded conv originals are disposed; the returned
  /// arrays are handed to a strict [update], which takes ownership.
  static Map<String, MlxArray> sanitize(
    Map<String, MlxArray> weights,
    WhisperConfig config,
  ) {
    switch (detectFormat(weights)) {
      case WhisperWeightFormat.huggingFace:
        return _sanitizeHuggingFace(weights);
      case WhisperWeightFormat.mlxWhisper:
        return _sanitizeMlxWhisper(weights, config);
    }
  }

  static Map<String, MlxArray> _sanitizeHuggingFace(
    Map<String, MlxArray> weights,
  ) {
    final sanitized = <String, MlxArray>{};
    weights.forEach((rawKey, value) {
      // proj_out is tied to embed_tokens; projectToVocab uses the embedding.
      if (rawKey == 'proj_out.weight' || rawKey == 'model.proj_out.weight') {
        value.dispose();
        return;
      }
      var key = rawKey;
      // Re-exports that drop the top-level `model.` still need it for lookup.
      if (!key.startsWith('model.') &&
          (key.startsWith('encoder.') || key.startsWith('decoder.'))) {
        key = 'model.$key';
      }
      if ((key == 'model.encoder.conv1.weight' ||
              key == 'model.encoder.conv2.weight') &&
          value.ndim == 3) {
        // PyTorch Conv1d [out, in, kernel] -> MLX Conv1d [out, kernel, in].
        final t = value.transposed(<int>[0, 2, 1]);
        value.dispose();
        sanitized[key] = t;
      } else {
        sanitized[key] = value;
      }
    });
    return sanitized;
  }

  static Map<String, MlxArray> _sanitizeMlxWhisper(
    Map<String, MlxArray> weights,
    WhisperConfig config,
  ) {
    final sanitized = <String, MlxArray>{};
    weights.forEach((rawKey, value) {
      if (rawKey == 'alignment_heads') {
        value.dispose();
        return;
      }
      final mapped = _remapMlxWhisperKey(rawKey);
      if (mapped == null) {
        value.dispose();
        return;
      }
      sanitized[mapped] = value;
    });

    // mlx-whisper omits the encoder positional embedding (a fixed sinusoid);
    // synthesise it so the strict update passes. Length is the model's
    // maxSourcePositions (1500 for real Whisper, the fixture's n_audio_ctx here)
    // — not hard-coded — so it matches the registered Embedding shape and the
    // slice mlx-whisper's AudioEncoder adds. Cast to conv2's dtype for f16 repos.
    const encPosKey = 'model.encoder.embed_positions.weight';
    final conv2 = sanitized['model.encoder.conv2.weight'];
    if (sanitized[encPosKey] == null && conv2 != null) {
      final channels = conv2.shape[0];
      final sinus = whisperSinusoids(config.maxSourcePositions, channels);
      if (sinus.dtype != conv2.dtype) {
        final cast = sinus.astype(conv2.dtype);
        sinus.dispose();
        sanitized[encPosKey] = cast;
      } else {
        sanitized[encPosKey] = sinus;
      }
    }
    return sanitized;
  }

  static String? _remapMlxWhisperKey(String rawKey) {
    if (rawKey == 'encoder.positional_embedding') {
      return 'model.encoder.embed_positions.weight';
    }
    if (rawKey == 'decoder.positional_embedding') {
      return 'model.decoder.embed_positions.weight';
    }
    if (rawKey == 'decoder.token_embedding.weight') {
      return 'model.decoder.embed_tokens.weight';
    }
    if (rawKey == 'encoder.conv1.weight' ||
        rawKey == 'encoder.conv1.bias' ||
        rawKey == 'encoder.conv2.weight' ||
        rawKey == 'encoder.conv2.bias') {
      return 'model.$rawKey';
    }
    if (rawKey.startsWith('encoder.ln_post.')) {
      return 'model.encoder.layer_norm.'
          '${rawKey.substring('encoder.ln_post.'.length)}';
    }
    if (rawKey.startsWith('decoder.ln.')) {
      return 'model.decoder.layer_norm.'
          '${rawKey.substring('decoder.ln.'.length)}';
    }
    for (final stem in const <String>['encoder', 'decoder']) {
      final blocksPrefix = '$stem.blocks.';
      if (!rawKey.startsWith(blocksPrefix)) continue;
      final rest = rawKey.substring(blocksPrefix.length);
      final dot = rest.indexOf('.');
      if (dot < 0) return null;
      final layerIndex = rest.substring(0, dot);
      final suffix = rest.substring(dot + 1);
      final mapped = _remapBlockSuffix(suffix, isDecoder: stem == 'decoder');
      if (mapped == null) return null;
      return 'model.$stem.layers.$layerIndex.$mapped';
    }
    return null;
  }

  static String? _remapBlockSuffix(String suffix, {required bool isDecoder}) {
    final attnLn = _stripPrefix(suffix, 'attn_ln.');
    if (attnLn != null) return 'self_attn_layer_norm.$attnLn';
    if (isDecoder) {
      final crossLn = _stripPrefix(suffix, 'cross_attn_ln.');
      if (crossLn != null) return 'encoder_attn_layer_norm.$crossLn';
    }
    final mlpLn = _stripPrefix(suffix, 'mlp_ln.');
    if (mlpLn != null) return 'final_layer_norm.$mlpLn';
    final mlp1 = _stripPrefix(suffix, 'mlp1.');
    if (mlp1 != null) return 'fc1.$mlp1';
    final mlp2 = _stripPrefix(suffix, 'mlp2.');
    if (mlp2 != null) return 'fc2.$mlp2';
    final attn = _stripPrefix(suffix, 'attn.');
    if (attn != null) return _remapAttnSuffix(attn, 'self_attn');
    if (isDecoder) {
      final cross = _stripPrefix(suffix, 'cross_attn.');
      if (cross != null) return _remapAttnSuffix(cross, 'encoder_attn');
    }
    return null;
  }

  static const Map<String, String> _attnNameMap = <String, String>{
    'query': 'q_proj',
    'key': 'k_proj',
    'value': 'v_proj',
    'out': 'out_proj',
  };

  static String? _remapAttnSuffix(String suffix, String container) {
    final dot = suffix.indexOf('.');
    if (dot < 0) return null;
    final projName = suffix.substring(0, dot);
    final tail = suffix.substring(dot + 1);
    final mappedProj = _attnNameMap[projName];
    if (mappedProj == null) return null;
    return '$container.$mappedProj.$tail';
  }

  static String? _stripPrefix(String s, String prefix) =>
      s.startsWith(prefix) ? s.substring(prefix.length) : null;

  /// Loads a Whisper model from [dir] (`config.json` + `generation_config.json`
  /// + one or more `*.safetensors`). Requires a local `tokenizer.json`; when
  /// absent, throws naming the `openai/whisper-*` fallback repos (the download
  /// itself is W3, not implemented here).
  static Future<WhisperModel> fromDirectory(Directory dir) async {
    final configText = await File('${dir.path}/config.json').readAsString();
    final config = WhisperConfig.fromJsonString(configText);

    WhisperGenerationConfig? generationConfig;
    final gcFile = File('${dir.path}/generation_config.json');
    if (gcFile.existsSync()) {
      generationConfig =
          WhisperGenerationConfig.fromJsonString(await gcFile.readAsString());
    }

    final model = WhisperModel(config, generationConfig: generationConfig);
    model.loadWeights(dir);

    final tokenizerFile = File('${dir.path}/tokenizer.json');
    if (!tokenizerFile.existsSync()) {
      throw StateError(
        'No tokenizer.json in ${dir.path}. mlx-community/whisper-* repos ship '
        'weights only; fetch the tokenizer from the sibling openai/whisper-* '
        'repo (whisper-tiny / -base / -small / -medium / -large-v3). The '
        'tokenizer fallback download is deferred to W3.',
      );
    }
    model._tokenizer = WhisperTokenizer.fromDirectory(
      dir.path,
      baseConfig: config,
      generationConfig: generationConfig,
    );
    return model;
  }

  /// Merges every `*.safetensors` shard in [dir], sanitizes both layouts into
  /// this port's registered names, and strict-updates the module tree. Exposed
  /// for the layer/decoder fixture tests (which skip the tokenizer).
  void loadWeights(Directory dir) {
    final shards = dir
        .listSync()
        .whereType<File>()
        .where((File f) => f.path.endsWith('.safetensors'))
        .toList()
      ..sort((File a, File b) => a.path.compareTo(b.path));
    if (shards.isEmpty) {
      throw StateError('No .safetensors files found in ${dir.path}.');
    }
    final weights = <String, MlxArray>{};
    for (final shard in shards) {
      weights.addAll(loadSafetensors(shard.path));
    }
    final sanitized = sanitize(weights, config);
    update(sanitized, strict: true);
  }

  // --- Generation -----------------------------------------------------------

  /// Transcribes mono 16 kHz [audio]. Optional [params] override
  /// [defaultGenerationParameters]; only `language`, `maxTokens`, and
  /// `temperature` affect this greedy path (chunking always uses the fixed 30 s
  /// window). Disposes all intermediates.
  @override
  SttOutput generate(Float32List audio, {SttGenerateParameters? params}) {
    final p = params ?? defaultGenerationParameters;
    final tokenizer = _tokenizer;
    if (tokenizer == null) {
      throw StateError(
        'WhisperTokenizer not loaded — call fromDirectory before generate.',
      );
    }
    final watch = Stopwatch()..start();
    final chunks = _chunkAudioFor30sWindows(audio);

    final allText = <String>[];
    final segments = <TranscriptionSegment>[];
    var totalPromptTokens = 0;
    var totalGenerationTokens = 0;
    String? detectedLanguage;

    for (final chunk in chunks) {
      final result = _transcribeChunk(chunk.audio, tokenizer, p);
      totalPromptTokens += result.promptTokens;
      totalGenerationTokens += result.generationTokens;
      detectedLanguage ??= result.language;

      final trimmed = result.text.trim();
      if (trimmed.isNotEmpty) {
        allText.add(trimmed);
        final durationSeconds = chunk.audio.length / WhisperAudioConfig.sampleRate;
        segments.add(TranscriptionSegment(
          start: chunk.offsetSeconds,
          end: chunk.offsetSeconds + durationSeconds,
          text: trimmed,
        ));
      }
    }

    watch.stop();
    final elapsed = watch.elapsedMicroseconds / 1e6;
    final combined = allText.join(' ');
    final totalTokens = totalPromptTokens + totalGenerationTokens;

    return SttOutput(
      text: combined,
      segments: segments.isEmpty ? null : segments,
      language: detectedLanguage ?? p.language,
      promptTokens: totalPromptTokens,
      generationTokens: totalGenerationTokens,
      totalTokens: totalTokens,
      promptTps: elapsed > 0 ? totalPromptTokens / elapsed : 0,
      generationTps: elapsed > 0 ? totalGenerationTokens / elapsed : 0,
      totalTime: elapsed,
    );
  }

  _ChunkResult _transcribeChunk(
    Float32List audio,
    WhisperTokenizer tokenizer,
    SttGenerateParameters params,
  ) {
    final audioArr = MlxArray.fromFloat32(audio, <int>[audio.length]);
    final features =
        whisperEncoderFeatures(audioArr, nMels: config.numMelBins);
    audioArr.dispose();
    final encoderHidden = encoder(features);
    features.dispose();

    final caches = <WhisperLayerCache>[
      for (var i = 0; i < config.decoderLayers; i++) WhisperLayerCache(),
    ];

    final promptIds =
        tokenizer.buildPromptTokens(params.language, task: 'transcribe');
    final promptArray = MlxArray.fromInt32(
      Int32List.fromList(promptIds),
      <int>[1, promptIds.length],
    );
    var hidden = decoder(
      promptArray,
      startPosition: 0,
      encoderHidden: encoderHidden,
      caches: caches,
    );
    promptArray.dispose();
    var logits = _lastLogits(hidden);
    hidden.dispose();
    eval(<MlxArray>[logits]);

    final generated = <int>[];
    final beginSuppress =
        generationConfig?.beginSuppressTokens ?? <int>[tokenizer.endOfTextId];
    final suppress = generationConfig?.suppressTokens ?? const <int>[];

    // max(1, min(params.maxTokens, maxTarget - prompt - 1)) (Swift).
    final upper = config.maxTargetPositions - promptIds.length - 1;
    final capped = params.maxTokens < upper ? params.maxTokens : upper;
    final maxTokens = capped < 1 ? 1 : capped;

    for (var step = 0; step < maxTokens; step++) {
      // Additive -1e9 suppression masks, in order: step-0 begin-suppress, then
      // the always-on suppress set, then everything at/after the timestamp
      // region. `replace` disposes only owned intermediates (never the base).
      var stepLogits = logits;
      var owned = false;
      void replace(MlxArray next) {
        if (identical(next, stepLogits)) return;
        if (owned) stepLogits.dispose();
        stepLogits = next;
        owned = true;
      }

      if (step == 0 && beginSuppress.isNotEmpty) {
        replace(_suppressLogits(stepLogits, beginSuppress));
      }
      if (suppress.isNotEmpty) {
        replace(_suppressLogits(stepLogits, suppress));
      }
      replace(_suppressFromIndex(stepLogits, tokenizer.timestampBeginId));

      final nextToken = _sample(stepLogits, params.temperature);
      if (owned) stepLogits.dispose();

      if (nextToken == tokenizer.endOfTextId) break;
      generated.add(nextToken);

      final position = promptIds.length + step;
      final tokenArray = MlxArray.fromInt32(
        Int32List.fromList(<int>[nextToken]),
        <int>[1, 1],
      );
      hidden = decoder(
        tokenArray,
        startPosition: position,
        encoderHidden: encoderHidden,
        caches: caches,
      );
      tokenArray.dispose();
      final nextLogits = _lastLogits(hidden);
      hidden.dispose();
      eval(<MlxArray>[nextLogits]);
      logits.dispose();
      logits = nextLogits;

      if (generated.length % 256 == 0) {
        clearCache();
      }
    }

    logits.dispose();
    encoderHidden.dispose();
    for (final cache in caches) {
      cache.dispose();
    }

    final text = tokenizer.decode(generated);
    // The language token sits at prompt index 1 for multilingual models.
    String? language;
    if (tokenizer.isMultilingual && promptIds.length > 1) {
      final langTokenId = promptIds[1];
      for (final entry in tokenizer.languageToId.entries) {
        if (entry.value == langTokenId) {
          language = entry.key;
          break;
        }
      }
    }
    return _ChunkResult(text, promptIds.length, generated.length, language);
  }

  /// `projectToVocab(hidden[0, -1])` → 1-D `[vocab]` logits for the last token.
  MlxArray _lastLogits(MlxArray hidden) {
    final tNew = hidden.shape[1];
    final d = hidden.shape[2];
    final slice = hidden.sliceAxis(1, begin: tNew - 1, end: tNew); // [1,1,d]
    final row = slice.reshaped(<int>[d]);
    slice.dispose();
    final logits = decoder.projectToVocab(row);
    row.dispose();
    return logits;
  }

  int _sample(MlxArray logits, double temperature) {
    final MlxArray idx;
    if (temperature <= 0) {
      final am = argMax(logits, axis: -1); // uint32 scalar
      idx = am.astype(DType.int32);
      am.dispose();
    } else {
      final scaled = logits / temperature;
      final expanded = scaled.expandedDimensions(0);
      scaled.dispose();
      final cat = categorical(expanded); // uint32 [1]
      expanded.dispose();
      idx = cat.astype(DType.int32);
      cat.dispose();
    }
    final value = idx.itemInt();
    idx.dispose();
    return value;
  }

  /// Adds `-1e9` at each id in [ids] (in range) to [logits]; returns a new
  /// array (callers only invoke this with a non-empty [ids]).
  MlxArray _suppressLogits(MlxArray logits, List<int> ids) {
    final length = logits.shape.last;
    final mask = Float32List(length);
    for (final id in ids) {
      if (id >= 0 && id < length) mask[id] = -1e9;
    }
    final maskArr = MlxArray.fromFloat32(mask, <int>[length]);
    final casted =
        maskArr.dtype == logits.dtype ? maskArr : maskArr.astype(logits.dtype);
    if (!identical(casted, maskArr)) maskArr.dispose();
    final out = add(logits, casted);
    casted.dispose();
    return out;
  }

  /// Adds `-1e9` at every index `>= fromIndex` to [logits]. Returns [logits]
  /// unchanged when [fromIndex] is at/beyond the vocab (the Swift no-op path).
  MlxArray _suppressFromIndex(MlxArray logits, int fromIndex) {
    final length = logits.shape.last;
    if (fromIndex >= length) return logits;
    final mask = Float32List(length);
    for (var i = fromIndex; i < length; i++) {
      mask[i] = -1e9;
    }
    final maskArr = MlxArray.fromFloat32(mask, <int>[length]);
    final casted =
        maskArr.dtype == logits.dtype ? maskArr : maskArr.astype(logits.dtype);
    if (!identical(casted, maskArr)) maskArr.dispose();
    final out = add(logits, casted);
    casted.dispose();
    return out;
  }

  // --- Chunking -------------------------------------------------------------

  List<_AudioChunk> _chunkAudioFor30sWindows(Float32List audio) {
    final windowSamples = WhisperAudioConfig.chunkLengthSamples;
    final total = audio.length;
    if (total <= windowSamples) {
      return <_AudioChunk>[_AudioChunk(audio, 0)];
    }
    final chunks = <_AudioChunk>[];
    var start = 0;
    while (start < total) {
      final end = start + windowSamples < total ? start + windowSamples : total;
      final slice = Float32List.sublistView(audio, start, end);
      chunks.add(_AudioChunk(
        Float32List.fromList(slice),
        start / WhisperAudioConfig.sampleRate,
      ));
      start = end;
    }
    return chunks;
  }

}

class _AudioChunk {
  _AudioChunk(this.audio, this.offsetSeconds);

  final Float32List audio;
  final double offsetSeconds;
}

class _ChunkResult {
  _ChunkResult(this.text, this.promptTokens, this.generationTokens, this.language);

  final String text;
  final int promptTokens;
  final int generationTokens;
  final String? language;
}
