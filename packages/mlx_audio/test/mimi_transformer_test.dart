import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/codecs/mimi/mimi.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

Map<String, MlxArray> weightsOf(GoldenCase g) => <String, MlxArray>{
      for (final e in g.tensors.entries)
        if (!e.key.startsWith('in_') && !e.key.startsWith('out_')) e.key: e.value,
    };

TransformerConfig smallCfg() => const TransformerConfig(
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

void main() {
  test('ProjectedTransformer: 3 cached calls exercise the context-4 window', () {
    final g = GoldenCase.load('projected_transformer', subdir: 'mimi');
    final pt = ProjectedTransformer(smallCfg(), 64, <int>[64]);
    pt.update(weightsOf(g));

    final cache = pt.makeCache();
    for (var i = 0; i < 3; i++) {
      final out = pt(g.input(i), cache)[0];
      expectAllClose(out, g.output(i), atol: g.atol, rtol: g.rtol);
      out.dispose();
    }
    for (final c in cache) {
      c.dispose();
    }
    g.dispose();
  });

  test('transformer registered names mirror the checkpoint tree', () {
    final pt = ProjectedTransformer(smallCfg(), 64, <int>[64]);
    final keys = pt.parameters().keys.toList()..sort();
    // input_proj / output_projs are absent (input_dim == output_dim == d_model).
    expect(keys.where((k) => k.startsWith('input_proj')), isEmpty);
    expect(keys.where((k) => k.startsWith('output_projs')), isEmpty);
    expect(
      keys,
      contains('transformer.layers.0.self_attn.in_proj.weight'),
    );
    expect(keys, contains('transformer.layers.1.layer_scale_2.scale'));
    expect(keys, contains('transformer.layers.0.gating.linear1.weight'));
  });
}
