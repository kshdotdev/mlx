import 'dart:io';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_model.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Backbone (PocketStreamingTransformer) streaming-cache forward parity over 3
/// calls, against the python oracle golden. Uses the committed fixture model's
/// backbone weights.
void main() {
  late PocketTTSModel model;

  setUpAll(() async {
    model = await PocketTTSModel.fromDirectory(_fixtureDir());
  });

  test('backbone forward matches oracle over 3 streaming calls', () {
    final g = GoldenCase.load('backbone_forward', subdir: 'pocket_tts');
    final tr = model.flowLm.transformer;
    final cache = tr.makeCache();
    final outs = <MlxArray>[];
    for (var i = 0; i < 3; i++) {
      final out = tr(g.input(i), cache);
      expectAllClose(out, g.output(i), atol: g.atol, rtol: g.rtol);
      outs.add(out);
    }
    for (final o in outs) {
      o.dispose();
    }
    for (final c in cache) {
      c.dispose();
    }
    g.dispose();
  });
}

Directory _fixtureDir() =>
    File(fixturePath('pocket_fixture/config.json')).parent;
