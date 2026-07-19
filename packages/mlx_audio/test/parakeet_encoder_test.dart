import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/stt/parakeet/nemo_attention.dart';
import 'package:mlx_audio/src/stt/parakeet/parakeet_conformer.dart';
import 'package:mlx_audio/src/stt/parakeet/parakeet_config.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Weight tensors of a golden case: everything that is not an `in_*` / `out_*`
/// I/O tensor. Feeds a strict [Module.update].
Map<String, MlxArray> weightsOf(GoldenCase g) => <String, MlxArray>{
      for (final e in g.tensors.entries)
        if (!e.key.startsWith('in_') && !e.key.startsWith('out_')) e.key: e.value,
    };

EncoderConfig encoderConfig({
  required int featIn,
  required int nLayers,
  required int dModel,
  required int nHeads,
  int subsamplingFactor = 8,
  int subsamplingConvChannels = 32,
  int convKernelSize = 9,
  int ffExpansionFactor = 4,
  bool useBias = true,
  bool xscaling = false,
}) =>
    EncoderConfig(
      featIn: featIn,
      nLayers: nLayers,
      dModel: dModel,
      nHeads: nHeads,
      ffExpansionFactor: ffExpansionFactor,
      subsamplingFactor: subsamplingFactor,
      selfAttentionModel: 'rel_pos',
      subsampling: 'dw_striding',
      convKernelSize: convKernelSize,
      subsamplingConvChannels: subsamplingConvChannels,
      posEmbMaxLen: 5000,
      useBias: useBias,
      xscaling: xscaling,
    );

void main() {
  test('relShift matches parakeet-mlx rel_shift', () {
    final g = GoldenCase.load('rel_shift', subdir: 'parakeet');
    final out = relShift(g.input(0));
    expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
    out.dispose();
    g.dispose();
  });

  test('RelPositionMultiHeadAttention matches parakeet-mlx module', () {
    final g = GoldenCase.load('attention_relpos', subdir: 'parakeet');
    final attn = RelPositionMultiHeadAttention(4, 128, bias: true);
    attn.update(weightsOf(g));

    final x = g.input(0);
    final out = attn(x, x, x, posEmb: g.named('in_pos'));
    expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
    out.dispose();
    g.dispose();
  });

  test('ConformerBlock matches parakeet-mlx module', () {
    final g = GoldenCase.load('conformer_block', subdir: 'parakeet');
    final cfg = encoderConfig(
      featIn: 128,
      nLayers: 1,
      dModel: 256,
      nHeads: 4,
      subsamplingConvChannels: 64,
      useBias: true,
    );
    final block = ConformerBlock(cfg);
    block.update(weightsOf(g));

    final out = block(g.input(0), posEmb: g.named('in_pos'));
    expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
    out.dispose();
    g.dispose();
  });

  test('ConformerEncoder matches parakeet-mlx module (output + lengths)', () {
    final g = GoldenCase.load('conformer_encoder', subdir: 'parakeet');
    final cfg = encoderConfig(
      featIn: 80,
      nLayers: 2,
      dModel: 128,
      nHeads: 4,
      subsamplingFactor: 8,
      subsamplingConvChannels: 32,
      convKernelSize: 9,
      useBias: false,
      xscaling: false,
    );
    final encoder = ConformerEncoder(cfg);
    encoder.update(weightsOf(g));

    final (out, outLengths) = encoder(g.input(0), lengths: g.named('in_lengths'));
    expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
    expect(outLengths.toInt32List(), g.named('out_lengths').toInt32List());

    out.dispose();
    outLengths.dispose();
    g.dispose();
  });
}
