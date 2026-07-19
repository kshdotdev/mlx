/// PocketTTS FlowLM flow network (`SimpleMLPAdaLN`) and its building blocks.
///
/// Dart port of python `mlx_audio.tts.models.pocket_tts.mlp` (mirroring
/// `PocketTTSMLP.swift`): a conditional AdaLN residual MLP with two timestep
/// embedders, a custom `(n-1)`-variance RMSNorm (`PocketRmsNorm`), AdaLN
/// `ResBlock`s, and a `FinalLayer` (affine-free LayerNorm + AdaLN). The
/// stateless activations inside python's `mlp` / `adaLN_modulation` lists
/// contribute no checkpoint keys, so those lists are registered here with the
/// explicit dotted keys the checkpoint uses (`mlp.0`, `mlp.2`, `mlp.3`,
/// `adaLN_modulation.1`). The frequency buffer `freqs` is a checkpoint key too.
library;

import 'dart:math' as math;

import 'package:mlx/mlx.dart';

/// `x * (1 + scale) + shift` (python `modulate`).
MlxArray _modulate(MlxArray x, MlxArray shift, MlxArray scale) {
  final onePlus = scale + 1;
  final scaled = multiply(x, onePlus);
  onePlus.dispose();
  final out = add(scaled, shift);
  scaled.dispose();
  return out;
}

/// Custom RMSNorm using the unbiased `(n-1)` variance (python `_rms_norm`
/// with `ddof=1`): `y = x * alpha * rsqrt(eps + var(x, ddof=1))`.
class PocketRmsNorm extends Module {
  PocketRmsNorm(int dim, {this.eps = 1e-5}) {
    param('alpha', ones(<int>[dim]));
  }
  final double eps;

  MlxArray call(MlxArray x) {
    final x32 = x.astype(DType.float32);
    final varr = variance(x32, axes: <int>[-1], keepDims: true, ddof: 1);
    final veps = varr + eps;
    varr.dispose();
    final inv = rsqrt(veps);
    veps.dispose();
    final alpha = paramOf('alpha')!;
    final ai = multiply(alpha, inv);
    inv.dispose();
    final y = multiply(x32, ai);
    x32.dispose();
    ai.dispose();
    final out = y.astype(x.dtype);
    if (!identical(out, y)) y.dispose();
    return out;
  }
}

/// Sinusoidal timestep embedder (`freqs` buffer + 2-layer MLP + RMSNorm).
class PocketTimestepEmbedder extends Module {
  PocketTimestepEmbedder(int hiddenSize,
      {int frequencyEmbeddingSize = 256, double maxPeriod = 10000.0}) {
    final half = frequencyEmbeddingSize ~/ 2;
    final ar = arange(0, half, dtype: DType.float32);
    final scaled = ar * (-math.log(maxPeriod) / half);
    ar.dispose();
    final f = exp(scaled);
    scaled.dispose();
    param('freqs', f);
    mlp0 = child('mlp.0', Linear(frequencyEmbeddingSize, hiddenSize));
    mlp2 = child('mlp.2', Linear(hiddenSize, hiddenSize));
    mlp3 = child('mlp.3', PocketRmsNorm(hiddenSize));
  }

  late final Linear mlp0;
  late final Linear mlp2;
  late final PocketRmsNorm mlp3;

  MlxArray call(MlxArray t) {
    var tt = t;
    var ownsTt = false;
    if (tt.ndim == 1) {
      tt = t.expandedDimensions(1);
      ownsTt = true;
    }
    final freqs = paramOf('freqs')!;
    final t32 = tt.astype(DType.float32);
    if (ownsTt) tt.dispose();
    final freqRow = freqs.reshaped(<int>[1, freqs.shape[0]]);
    final args = multiply(t32, freqRow);
    t32.dispose();
    freqRow.dispose();
    final co = cos(args);
    final si = sin(args);
    args.dispose();
    final embedding = concatenated(<MlxArray>[co, si], axis: -1);
    co.dispose();
    si.dispose();
    final a = mlp0(embedding);
    embedding.dispose();
    final b = silu(a);
    a.dispose();
    final c = mlp2(b);
    b.dispose();
    final out = mlp3(c);
    c.dispose();
    return out;
  }
}

/// AdaLN residual block (python `ResBlock`).
class PocketResBlock extends Module {
  PocketResBlock(int channels) {
    inLn = child('in_ln', LayerNorm(channels, eps: 1e-6));
    mlp0 = child('mlp.0', Linear(channels, channels));
    mlp2 = child('mlp.2', Linear(channels, channels));
    adaLn1 = child('adaLN_modulation.1', Linear(channels, 3 * channels));
  }

  late final LayerNorm inLn;
  late final Linear mlp0;
  late final Linear mlp2;
  late final Linear adaLn1;

  MlxArray call(MlxArray x, MlxArray y) {
    final sy = silu(y);
    final modulation = adaLn1(sy);
    sy.dispose();
    final parts = split(modulation, 3, axis: -1);
    modulation.dispose();
    final shift = parts[0];
    final scale = parts[1];
    final gate = parts[2];

    final ln = inLn(x);
    final mod = _modulate(ln, shift, scale);
    ln.dispose();
    shift.dispose();
    scale.dispose();

    final a = mlp0(mod);
    mod.dispose();
    final b = silu(a);
    a.dispose();
    final h = mlp2(b);
    b.dispose();

    final gh = multiply(gate, h);
    gate.dispose();
    h.dispose();
    final out = add(x, gh);
    gh.dispose();
    return out;
  }
}

/// Output projection with AdaLN + affine-free LayerNorm (python `FinalLayer`).
class PocketFinalLayer extends Module {
  PocketFinalLayer(int modelChannels, int outChannels) {
    normFinal =
        child('norm_final', LayerNorm(modelChannels, eps: 1e-6, affine: false));
    linear = child('linear', Linear(modelChannels, outChannels));
    adaLn1 = child('adaLN_modulation.1', Linear(modelChannels, 2 * modelChannels));
  }

  late final LayerNorm normFinal;
  late final Linear linear;
  late final Linear adaLn1;

  MlxArray call(MlxArray x, MlxArray c) {
    final sc = silu(c);
    final modulation = adaLn1(sc);
    sc.dispose();
    final parts = split(modulation, 2, axis: -1);
    modulation.dispose();
    final shift = parts[0];
    final scale = parts[1];

    final nf = normFinal(x);
    final mod = _modulate(nf, shift, scale);
    nf.dispose();
    shift.dispose();
    scale.dispose();
    final out = linear(mod);
    mod.dispose();
    return out;
  }
}

/// Conditional AdaLN residual MLP (python `SimpleMLPAdaLN`).
class SimpleMLPAdaLN extends Module {
  SimpleMLPAdaLN({
    required int inChannels,
    required this.modelChannels,
    required int outChannels,
    required int condChannels,
    required int numResBlocks,
    this.numTimeConds = 2,
  }) {
    if (numTimeConds == 1) {
      throw ArgumentError('num_time_conds must be != 1 for AdaLN conditioning');
    }
    timeEmbed = children(
      'time_embed',
      <PocketTimestepEmbedder>[
        for (var i = 0; i < numTimeConds; i++)
          PocketTimestepEmbedder(modelChannels),
      ],
    );
    condEmbed = child('cond_embed', Linear(condChannels, modelChannels));
    inputProj = child('input_proj', Linear(inChannels, modelChannels));
    resBlocks = children(
      'res_blocks',
      <PocketResBlock>[
        for (var i = 0; i < numResBlocks; i++) PocketResBlock(modelChannels),
      ],
    );
    finalLayer = child('final_layer', PocketFinalLayer(modelChannels, outChannels));
  }

  final int modelChannels;
  final int numTimeConds;
  late final List<PocketTimestepEmbedder> timeEmbed;
  late final Linear condEmbed;
  late final Linear inputProj;
  late final List<PocketResBlock> resBlocks;
  late final PocketFinalLayer finalLayer;

  /// `flow_net(c, s, t, x)` → velocity field prediction `[B, outChannels]`.
  MlxArray call(MlxArray c, MlxArray s, MlxArray t, MlxArray x) {
    final ts = <MlxArray>[s, t];
    var xx = inputProj(x);

    var tCombined = zeros(<int>[xx.shape[0], modelChannels]);
    for (var idx = 0; idx < timeEmbed.length; idx++) {
      final emb = timeEmbed[idx](ts[idx]);
      final sum = add(tCombined, emb);
      tCombined.dispose();
      emb.dispose();
      tCombined = sum;
    }
    final tAvg = tCombined / numTimeConds;
    tCombined.dispose();

    final cc = condEmbed(c);
    final y = add(tAvg, cc);
    tAvg.dispose();
    cc.dispose();

    for (final block in resBlocks) {
      final next = block(xx, y);
      xx.dispose();
      xx = next;
    }
    final out = finalLayer(xx, y);
    xx.dispose();
    y.dispose();
    return out;
  }
}
