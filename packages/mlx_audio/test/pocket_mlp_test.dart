import 'dart:io';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_mlp.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_model.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// SimpleMLPAdaLN (flow net) forward parity at fixed (cond, s, t, x), plus a
/// PocketRmsNorm (n-1 variance) unit check.
void main() {
  late PocketTTSModel model;

  setUpAll(() async {
    model = await PocketTTSModel.fromDirectory(_fixtureDir());
  });

  test('flow net forward matches oracle', () {
    final g = GoldenCase.load('flow_net_forward', subdir: 'pocket_tts');
    final out = model.flowLm.flowNetModule(
        g.named('in_c'), g.named('in_s'), g.named('in_t'), g.named('in_x'));
    expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
    out.dispose();
    g.dispose();
  });

  test('PocketRmsNorm uses the (n-1) variance', () {
    // For x = [1, 2, 3, 4] the ddof=1 variance is 1.6666..., so
    // y = x / sqrt(var + eps) with alpha = 1.
    final norm = PocketRmsNorm(4, eps: 0.0);
    final x = MlxArray.fromList(<double>[1, 2, 3, 4], <int>[1, 4]);
    final y = norm(x);
    final vals = y.toFloat32List();
    final inv = 1.0 / 1.2909944; // 1/sqrt(1.66667)
    for (var i = 0; i < 4; i++) {
      expect(vals[i], closeTo((i + 1) * inv, 1e-4));
    }
    x.dispose();
    y.dispose();
  });
}

Directory _fixtureDir() =>
    File(fixturePath('pocket_fixture/config.json')).parent;
