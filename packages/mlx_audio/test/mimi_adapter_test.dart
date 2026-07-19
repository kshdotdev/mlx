import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/codecs/mimi/mimi.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

SeanetConfig smallSeanet() => const SeanetConfig(
      dimension: 64,
      channels: 1,
      causal: true,
      nfilters: 8,
      nresidualLayers: 1,
      ratios: <int>[6, 5, 4],
      ksize: 7,
      residualKsize: 3,
      lastKsize: 3,
      dilationBase: 2,
      padMode: 'constant',
      trueSkip: true,
      compress: 2,
    );

TransformerConfig smallTransformer() => const TransformerConfig(
      dModel: 64,
      numHeads: 4,
      numLayers: 2,
      causal: true,
      layerScale: 0.01,
      context: 4,
      maxPeriod: 10000,
      dimFeedforward: 128,
      convLayout: true,
    );

MimiAdapter buildAdapter() => MimiAdapter.build(
      seanet: smallSeanet(),
      transformer: smallTransformer(),
      quantizerDim: 64,
      quantizerOutDim: 64,
      inputDimension: 64,
      outputDimensions: <int>[64],
      frameRate: 8.0,
      sampleRate: 1920,
      channels: 1,
    );

void main() {
  test('MimiAdapter binds the fixture checkpoint strictly (no key drift)', () {
    final adapter = buildAdapter();
    final weights = loadSafetensors(fixturePath('mimi_fixture/model.safetensors'));
    // Strict update throws on any missing/unexpected/mis-shaped key.
    adapter.update(weights, strict: true);
    expect(adapter.downsample, isNotNull);
    expect(adapter.upsample, isNotNull);
    for (final w in weights.values) {
      w.dispose();
    }
  });

  test('decodeStep 5-frame streaming sequence matches the oracle', () {
    final adapter = buildAdapter();
    final weights = loadSafetensors(fixturePath('mimi_fixture/model.safetensors'));
    adapter.update(weights, strict: true);

    final g = GoldenCase.load('decode_step', subdir: 'mimi');
    adapter.resetState();

    final steps = <MlxArray>[];
    for (var i = 0; i < 5; i++) {
      final out = adapter.decodeStep(g.input(i));
      expectAllClose(out, g.output(i), atol: g.atol, rtol: g.rtol);
      steps.add(out);
    }
    final concat = concatenated(steps, axis: 2);
    expectAllClose(concat, g.named('out_concat'), atol: g.atol, rtol: g.rtol);

    concat.dispose();
    for (final s in steps) {
      s.dispose();
    }
    for (final w in weights.values) {
      w.dispose();
    }
    g.dispose();
  });
}
