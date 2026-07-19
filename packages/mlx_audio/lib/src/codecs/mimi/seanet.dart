/// Mimi SEANet encoder/decoder (Dart port of
/// `mlx_audio.codec.models.mimi.modules.seanet`, mirroring the Swift
/// `MLXAudioCodecs/Mimi/Seanet.swift`).
///
/// Registered names mirror the checkpoint tree: `init_conv1d`, `layers.N`,
/// `final_conv1d`; each encoder layer has `residuals.N` + `downsample`, each
/// decoder layer `upsample` + `residuals.N`; each resnet block `block.N`
/// (+ `shortcut` when `trueSkip` is false). Every `elu` uses alpha = 1.
library;

import 'package:mlx/mlx.dart';

import 'mimi_conv.dart';

/// SEANet dimensions (python `SeanetConfig`).
class SeanetConfig {
  const SeanetConfig({
    required this.dimension,
    required this.channels,
    required this.causal,
    required this.nfilters,
    required this.nresidualLayers,
    required this.ratios,
    required this.ksize,
    required this.residualKsize,
    required this.lastKsize,
    required this.dilationBase,
    required this.padMode,
    required this.trueSkip,
    required this.compress,
  });

  final int dimension;
  final int channels;
  final bool causal;
  final int nfilters;
  final int nresidualLayers;
  final List<int> ratios;
  final int ksize;
  final int residualKsize;
  final int lastKsize;
  final int dilationBase;
  final String padMode;
  final bool trueSkip;
  final int compress;
}

/// Residual block of streamable convs with a streaming-safe skip add
/// (python `SeanetResnetBlock`).
class SeanetResnetBlock extends Module {
  SeanetResnetBlock(SeanetConfig cfg, int dim, List<(int, int)> ksizesAndDilations) {
    final hidden = dim ~/ cfg.compress;
    final layers = <StreamableConv1d>[];
    for (var i = 0; i < ksizesAndDilations.length; i++) {
      final (ksize, dilation) = ksizesAndDilations[i];
      final inC = i == 0 ? dim : hidden;
      final outC = i == ksizesAndDilations.length - 1 ? dim : hidden;
      layers.add(StreamableConv1d(
        inChannels: inC,
        outChannels: outC,
        ksize: ksize,
        stride: 1,
        dilation: dilation,
        groups: 1,
        bias: true,
        causal: cfg.causal,
        padMode: cfg.padMode,
      ));
    }
    block = children('block', layers);
    streamingAdd = child('streaming_add', StreamingAdd());
    if (!cfg.trueSkip) {
      shortcut = child(
        'shortcut',
        StreamableConv1d(
          inChannels: dim,
          outChannels: dim,
          ksize: 1,
          stride: 1,
          dilation: 1,
          groups: 1,
          bias: true,
          causal: cfg.causal,
          padMode: cfg.padMode,
        ),
      );
    }
  }

  late final List<StreamableConv1d> block;
  late final StreamingAdd streamingAdd;
  StreamableConv1d? shortcut;

  void resetState() {
    shortcut?.resetState();
    streamingAdd.resetState();
    for (final b in block) {
      b.resetState();
    }
  }

  MlxArray call(MlxArray xs) {
    var x = xs;
    var owns = false;
    for (final b in block) {
      final e = elu(x, alpha: 1.0);
      if (owns) x.dispose();
      final y = b(e);
      e.dispose();
      x = y;
      owns = true;
    }
    final MlxArray out;
    if (shortcut != null) {
      final sc = shortcut!(xs);
      out = add(x, sc);
      sc.dispose();
    } else {
      out = add(x, xs);
    }
    if (owns) x.dispose();
    return out;
  }

  MlxArray step(MlxArray xs) {
    var x = xs;
    var owns = false;
    for (final b in block) {
      final e = elu(x, alpha: 1.0);
      if (owns) x.dispose();
      final y = b.step(e);
      e.dispose();
      x = y;
      owns = true;
    }
    final MlxArray out;
    if (shortcut != null) {
      final sc = shortcut!.step(xs);
      out = streamingAdd.step(x, sc);
      sc.dispose();
    } else {
      out = streamingAdd.step(x, xs);
    }
    if (owns) x.dispose();
    return out;
  }
}

/// One encoder stage: residual blocks then a strided downsample
/// (python `EncoderLayer`; downsample is always causal).
class EncoderLayer extends Module {
  EncoderLayer(SeanetConfig cfg, int ratio, int mult) {
    final res = <SeanetResnetBlock>[];
    var dilation = 1;
    for (var i = 0; i < cfg.nresidualLayers; i++) {
      res.add(SeanetResnetBlock(
        cfg,
        mult * cfg.nfilters,
        <(int, int)>[(cfg.residualKsize, dilation), (1, 1)],
      ));
      dilation *= cfg.dilationBase;
    }
    residuals = children('residuals', res);
    downsample = child(
      'downsample',
      StreamableConv1d(
        inChannels: mult * cfg.nfilters,
        outChannels: mult * cfg.nfilters * 2,
        ksize: ratio * 2,
        stride: ratio,
        dilation: 1,
        groups: 1,
        bias: true,
        causal: true,
        padMode: cfg.padMode,
      ),
    );
  }

  late final List<SeanetResnetBlock> residuals;
  late final StreamableConv1d downsample;

  void resetState() {
    downsample.resetState();
    for (final r in residuals) {
      r.resetState();
    }
  }

  MlxArray call(MlxArray xs) {
    var x = xs;
    var owns = false;
    for (final r in residuals) {
      final y = r(x);
      if (owns) x.dispose();
      x = y;
      owns = true;
    }
    final e = elu(x, alpha: 1.0);
    if (owns) x.dispose();
    final out = downsample(e);
    e.dispose();
    return out;
  }

  MlxArray step(MlxArray xs) {
    var x = xs;
    var owns = false;
    for (final r in residuals) {
      final y = r.step(x);
      if (owns) x.dispose();
      x = y;
      owns = true;
    }
    final e = elu(x, alpha: 1.0);
    if (owns) x.dispose();
    final out = downsample.step(e);
    e.dispose();
    return out;
  }
}

/// SEANet encoder (python `SeanetEncoder`).
class SeanetEncoder extends Module {
  SeanetEncoder(SeanetConfig cfg) {
    var mult = 1;
    initConv1d = child(
      'init_conv1d',
      StreamableConv1d(
        inChannels: cfg.channels,
        outChannels: mult * cfg.nfilters,
        ksize: cfg.ksize,
        stride: 1,
        dilation: 1,
        groups: 1,
        bias: true,
        causal: cfg.causal,
        padMode: cfg.padMode,
      ),
    );
    final encLayers = <EncoderLayer>[];
    for (final ratio in cfg.ratios.reversed) {
      encLayers.add(EncoderLayer(cfg, ratio, mult));
      mult *= 2;
    }
    layers = children('layers', encLayers);
    finalConv1d = child(
      'final_conv1d',
      StreamableConv1d(
        inChannels: mult * cfg.nfilters,
        outChannels: cfg.dimension,
        ksize: cfg.lastKsize,
        stride: 1,
        dilation: 1,
        groups: 1,
        bias: true,
        causal: cfg.causal,
        padMode: cfg.padMode,
      ),
    );
  }

  late final StreamableConv1d initConv1d;
  late final List<EncoderLayer> layers;
  late final StreamableConv1d finalConv1d;

  void resetState() {
    initConv1d.resetState();
    finalConv1d.resetState();
    for (final l in layers) {
      l.resetState();
    }
  }

  MlxArray call(MlxArray xs) {
    var x = initConv1d(xs);
    for (final l in layers) {
      final y = l(x);
      x.dispose();
      x = y;
    }
    final e = elu(x, alpha: 1.0);
    x.dispose();
    final out = finalConv1d(e);
    e.dispose();
    return out;
  }

  MlxArray step(MlxArray xs) {
    var x = initConv1d.step(xs);
    for (final l in layers) {
      final y = l.step(x);
      x.dispose();
      x = y;
    }
    final e = elu(x, alpha: 1.0);
    x.dispose();
    final out = finalConv1d.step(e);
    e.dispose();
    return out;
  }
}

/// One decoder stage: a transposed upsample then residual blocks
/// (python `DecoderLayer`).
class DecoderLayer extends Module {
  DecoderLayer(SeanetConfig cfg, int ratio, int mult) {
    upsample = child(
      'upsample',
      StreamableConvTranspose1d(
        inChannels: mult * cfg.nfilters,
        outChannels: mult * cfg.nfilters ~/ 2,
        ksize: ratio * 2,
        stride: ratio,
        groups: 1,
        bias: true,
        causal: cfg.causal,
      ),
    );
    final res = <SeanetResnetBlock>[];
    var dilation = 1;
    for (var i = 0; i < cfg.nresidualLayers; i++) {
      res.add(SeanetResnetBlock(
        cfg,
        mult * cfg.nfilters ~/ 2,
        <(int, int)>[(cfg.residualKsize, dilation), (1, 1)],
      ));
      dilation *= cfg.dilationBase;
    }
    residuals = children('residuals', res);
  }

  late final StreamableConvTranspose1d upsample;
  late final List<SeanetResnetBlock> residuals;

  void resetState() {
    upsample.resetState();
    for (final r in residuals) {
      r.resetState();
    }
  }

  MlxArray call(MlxArray xs) {
    final e = elu(xs, alpha: 1.0);
    var x = upsample(e);
    e.dispose();
    for (final r in residuals) {
      final y = r(x);
      x.dispose();
      x = y;
    }
    return x;
  }

  MlxArray step(MlxArray xs) {
    final e = elu(xs, alpha: 1.0);
    var x = upsample.step(e);
    e.dispose();
    for (final r in residuals) {
      final y = r.step(x);
      x.dispose();
      x = y;
    }
    return x;
  }
}

/// SEANet decoder (python `SeanetDecoder`).
class SeanetDecoder extends Module {
  SeanetDecoder(SeanetConfig cfg) {
    var mult = 1 << cfg.ratios.length;
    initConv1d = child(
      'init_conv1d',
      StreamableConv1d(
        inChannels: cfg.dimension,
        outChannels: mult * cfg.nfilters,
        ksize: cfg.ksize,
        stride: 1,
        dilation: 1,
        groups: 1,
        bias: true,
        causal: cfg.causal,
        padMode: cfg.padMode,
      ),
    );
    final decLayers = <DecoderLayer>[];
    for (final ratio in cfg.ratios) {
      decLayers.add(DecoderLayer(cfg, ratio, mult));
      mult ~/= 2;
    }
    layers = children('layers', decLayers);
    finalConv1d = child(
      'final_conv1d',
      StreamableConv1d(
        inChannels: cfg.nfilters,
        outChannels: cfg.channels,
        ksize: cfg.lastKsize,
        stride: 1,
        dilation: 1,
        groups: 1,
        bias: true,
        causal: cfg.causal,
        padMode: cfg.padMode,
      ),
    );
  }

  late final StreamableConv1d initConv1d;
  late final List<DecoderLayer> layers;
  late final StreamableConv1d finalConv1d;

  void resetState() {
    initConv1d.resetState();
    finalConv1d.resetState();
    for (final l in layers) {
      l.resetState();
    }
  }

  MlxArray call(MlxArray xs) {
    var x = initConv1d(xs);
    for (final l in layers) {
      final y = l(x);
      x.dispose();
      x = y;
    }
    final e = elu(x, alpha: 1.0);
    x.dispose();
    final out = finalConv1d(e);
    e.dispose();
    return out;
  }

  MlxArray step(MlxArray xs) {
    var x = initConv1d.step(xs);
    for (final l in layers) {
      final y = l.step(x);
      x.dispose();
      x = y;
    }
    final e = elu(x, alpha: 1.0);
    x.dispose();
    final out = finalConv1d.step(e);
    e.dispose();
    return out;
  }
}
