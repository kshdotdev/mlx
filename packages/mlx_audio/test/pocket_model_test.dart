import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/core/audio_io.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_model.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// PocketTTS end-to-end generation parity: a seeded fixture 6-frame generate
/// (latents + waveform) and — behind the `weights` tag — the seeded real
/// checkpoint generate vs the python oracle (the milestone headline).
void main() {
  group('fixture generate', () {
    late PocketTTSModel model;

    setUpAll(() async {
      model = await PocketTTSModel.fromDirectory(_fixtureDir());
    });

    test('seeded 6-frame generate matches oracle (latents + waveform)', () {
      final g = GoldenCase.load('fixture_generate', subdir: 'pocket_tts');
      const seed = 42; // gen_pocket_goldens SEED_FIXTURE_GEN
      const tokens = <int>[5, 12, 7, 3, 99, 1];

      final (latentsArr, waveArr) = _manualGenerate(model, 'fixturevoice', tokens, 6, seed);
      // atol_waveform (0.001) is documented in fixture_generate.json.
      expectAllClose(latentsArr, g.named('out_latents'), atol: g.atol, rtol: g.rtol);
      expectAllClose(waveArr, g.named('out_waveform'), atol: 1e-3, rtol: g.rtol);
      latentsArr.dispose();
      waveArr.dispose();
      g.dispose();
    });
  });

  group('real checkpoint', () {
    test('seeded generate matches python oracle (latents + waveform)', () async {
      final dir = _realDir();
      final model = await PocketTTSModel.fromDirectory(dir);
      final g = GoldenCase.load('real_generate', subdir: 'pocket_tts');
      const seed = 1234; // gen_pocket_goldens SEED_REAL

      final latents = <MlxArray>[];
      randomSeed(seed);
      final audio = model.generate(
        'Hello, this is a test of the PocketTTS model.',
        voice: 'alba',
        temperature: 0.7,
        collectLatents: latents,
      );

      final latentsArr = stacked(latents, axis: 0);
      for (final l in latents) {
        l.dispose();
      }

      // Root-cause aid: compare the latent sequence first (first-divergence
      // frame), then the waveform.
      expectAllClose(latentsArr, g.named('out_latents'), atol: 1e-4, rtol: 1e-4);
      expectAllClose(audio, g.named('out_waveform'), atol: 1e-3, rtol: 1e-4);

      // Report duration / RMS for the record.
      final n = audio.shape[0];
      final sq = multiply(audio, audio);
      final ms = mean(sq);
      final rms = sqrt(ms);
      // ignore: avoid_print
      print('real_generate: samples=$n duration=${n / model.sampleRate}s '
          'rms=${rms.item()}');
      sq.dispose();
      ms.dispose();
      rms.dispose();

      // Also write the waveform out as a float32 WAV to a temp path (brief:
      // exercise the WAV-writer end-to-end on the real generate output).
      final tmp = Directory.systemTemp.createTempSync('pocket_real_generate');
      addTearDown(() => tmp.deleteSync(recursive: true));
      final wavPath = '${tmp.path}/real_generate.wav';
      writeWavFloat32(wavPath, audio.toFloat32List(), model.sampleRate);
      expect(File(wavPath).existsSync(), isTrue);
      // Header (44 bytes) + 4 bytes/sample float32 PCM.
      expect(File(wavPath).lengthSync(), 44 + n * 4);

      latentsArr.dispose();
      audio.dispose();
      g.dispose();
    }, tags: 'weights');
  });
}

/// Drives the seeded manual generate loop (mirrors the oracle
/// `run_manual_generate`): prime the voice, prime fixed text tokens, then N raw
/// steps (no EOS break), collecting stacked latents `[N, ldim]` and the
/// concatenated waveform.
(MlxArray, MlxArray) _manualGenerate(
    PocketTTSModel model, String voice, List<int> tokens, int frames, int seed) {
  randomSeed(seed);
  final emb = model.loadPredefinedVoice(voice)!;
  final state = model.initState();
  final (o0, e0) = model.runFlowLM(state, audioConditioning: emb);
  o0.dispose();
  e0.dispose();
  model.sliceFlowCache(state, emb.shape[1]);
  emb.dispose();

  final promptNumFrames = model.getFlowCacheNumFrames(state);
  model.sliceFlowCache(state, promptNumFrames);
  model.mimi.resetState();

  final tok = MlxArray.fromInt32(Int32List.fromList(tokens), <int>[1, tokens.length]);
  final (o1, e1) = model.runFlowLM(state, textTokens: tok);
  tok.dispose();
  o1.dispose();
  e1.dispose();

  var backboneInput = full(<int>[1, 1, model.flowLm.ldim], double.nan);
  final latents = <MlxArray>[];
  final waves = <MlxArray>[];
  for (var i = 0; i < frames; i++) {
    final (nextLatent, isEos) = model.runFlowLM(state, backboneInputLatents: backboneInput);
    isEos.dispose();
    latents.add(nextLatent.squeezed());
    final audio = model.decodeLatentToAudio(nextLatent);
    waves.add(audio.squeezed());
    audio.dispose();
    backboneInput.dispose();
    backboneInput = nextLatent;
  }
  backboneInput.dispose();
  state.dispose();

  final latentsArr = stacked(latents, axis: 0);
  final waveArr = concatenated(waves, axis: 0);
  for (final l in latents) {
    l.dispose();
  }
  for (final w in waves) {
    w.dispose();
  }
  return (latentsArr, waveArr);
}

Directory _fixtureDir() => File(fixturePath('pocket_fixture/config.json')).parent;

Directory _realDir() {
  for (final rel in <String>[
    '.cache/models/pocket-tts',
    '../../.cache/models/pocket-tts',
  ]) {
    if (File('$rel/model.safetensors').existsSync()) return Directory(rel);
  }
  throw StateError('.cache/models/pocket-tts not found; download the checkpoint.');
}
