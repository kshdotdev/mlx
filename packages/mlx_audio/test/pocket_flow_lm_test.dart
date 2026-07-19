import 'dart:io';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_model.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// One full FlowLM step (backbone + EOS readback + SEEDED noise + LSD decode)
/// against the python oracle golden. Exercises cross-language RNG parity: the
/// Dart test seeds identically immediately before the step.
void main() {
  late PocketTTSModel model;

  setUpAll(() async {
    model = await PocketTTSModel.fromDirectory(_fixtureDir());
  });

  // Matches gen_pocket_goldens.py SEED_FLOW_STEP (recorded in flow_step.json).
  const seed = 1234;

  test('flow step matches oracle with seeded noise', () {
    final g = GoldenCase.load('flow_step', subdir: 'pocket_tts');
    final cache = model.flowLm.makeCache();
    randomSeed(seed);
    final (nextLatent, isEos) = model.flowLm.call(
      sequence: g.named('in_sequence'),
      textEmbeddings: g.named('in_text_embeddings'),
      cache: cache,
      lsdDecodeSteps: 1,
      temperature: 0.7,
      noiseClamp: null,
      eosThreshold: -4.0,
    );
    expectAllClose(nextLatent, g.named('out_latent'), atol: g.atol, rtol: g.rtol);
    expectAllClose(isEos, g.named('out_iseos'), atol: 0, rtol: 0);
    nextLatent.dispose();
    isEos.dispose();
    for (final c in cache) {
      c.dispose();
    }
    g.dispose();
  });
}

Directory _fixtureDir() =>
    File(fixturePath('pocket_fixture/config.json')).parent;
