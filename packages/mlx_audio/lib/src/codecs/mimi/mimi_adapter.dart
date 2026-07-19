/// PocketTTS Mimi adapter (Dart port of
/// `mlx_audio.tts.models.pocket_tts.mimi.{DummyQuantizer, MimiAdapter}`,
/// mirroring the Swift `PocketTTSMimiAdapter.swift`).
///
/// The adapter's streaming state = the decoder caches (one [KvCacheSimple] per
/// decoder-transformer layer) + every streamable conv's buffers + the upsample
/// overlap-add tail. [decodeStep] threads a single latent frame through
/// `upsample.step → decoder_transformer(cache) → decoder.step`.
///
/// Registered names mirror the checkpoint exactly (no remap): `encoder`,
/// `decoder`, `encoder_transformer`, `decoder_transformer`, `quantizer`,
/// and (when the frame rates differ) `downsample` / `upsample`.
library;

import 'package:mlx/mlx.dart';

import 'mimi_conv.dart';
import 'mimi_transformer.dart';
import 'seanet.dart';

/// Single 1x1 conv "quantizer" used by PocketTTS (python `DummyQuantizer`);
/// registers the conv under `output_proj`.
class DummyQuantizer extends Module {
  DummyQuantizer(int dimension, int outputDimension) {
    outputProj = child(
      'output_proj',
      MimiConv1d(dimension, outputDimension, 1,
          stride: 1, padding: 0, groups: 1, dilation: 1, bias: false),
    );
  }

  late final MimiConv1d outputProj;

  MlxArray call(MlxArray x) => outputProj(x);
}

/// The Mimi codec adapter used by PocketTTS for streaming decode.
class MimiAdapter extends Module {
  MimiAdapter({
    required SeanetEncoder encoder,
    required SeanetDecoder decoder,
    required DummyQuantizer quantizer,
    required ProjectedTransformer encoderTransformer,
    required ProjectedTransformer decoderTransformer,
    required this.frameRate,
    required this.encoderFrameRate,
    required this.sampleRate,
    required this.channels,
    required this.dimension,
  }) {
    this.encoder = child('encoder', encoder);
    this.decoder = child('decoder', decoder);
    this.encoderTransformer = child('encoder_transformer', encoderTransformer);
    this.decoderTransformer = child('decoder_transformer', decoderTransformer);
    this.quantizer = child('quantizer', quantizer);

    if (encoderFrameRate != frameRate) {
      final strideDouble = encoderFrameRate / frameRate;
      if (strideDouble != strideDouble.floorToDouble()) {
        throw ArgumentError('Only integer strides are supported, got $strideDouble');
      }
      final stride = strideDouble.toInt();
      downsample = child('downsample',
          ConvDownsample1d(stride: stride, dim: dimension, causal: true));
      upsample = child('upsample',
          ConvTrUpsample1d(stride: stride, dim: dimension, causal: true));
    }

    encoderCache = encoderTransformer.makeCache();
    decoderCache = decoderTransformer.makeCache();
  }

  /// Builds an adapter from scaled/real configs (python `from_config`).
  factory MimiAdapter.build({
    required SeanetConfig seanet,
    required TransformerConfig transformer,
    required int quantizerDim,
    required int quantizerOutDim,
    required int inputDimension,
    required List<int> outputDimensions,
    required double frameRate,
    required int sampleRate,
    required int channels,
  }) {
    final encoder = SeanetEncoder(seanet);
    final decoder = SeanetDecoder(seanet);
    final encT = ProjectedTransformer(transformer, inputDimension, outputDimensions);
    final decT = ProjectedTransformer(transformer, inputDimension, outputDimensions);
    final quant = DummyQuantizer(quantizerDim, quantizerOutDim);
    final ratioProd = seanet.ratios.reduce((a, b) => a * b);
    final encoderFrameRate = sampleRate / ratioProd;
    return MimiAdapter(
      encoder: encoder,
      decoder: decoder,
      quantizer: quant,
      encoderTransformer: encT,
      decoderTransformer: decT,
      frameRate: frameRate,
      encoderFrameRate: encoderFrameRate,
      sampleRate: sampleRate,
      channels: channels,
      dimension: transformer.dModel,
    );
  }

  late final SeanetEncoder encoder;
  late final SeanetDecoder decoder;
  late final ProjectedTransformer encoderTransformer;
  late final ProjectedTransformer decoderTransformer;
  late final DummyQuantizer quantizer;
  ConvDownsample1d? downsample;
  ConvTrUpsample1d? upsample;

  final double frameRate;
  final double encoderFrameRate;
  final int sampleRate;
  final int channels;
  final int dimension;

  late final List<KvCacheSimple> encoderCache;
  late final List<KvCacheSimple> decoderCache;

  int get frameSize => (sampleRate / frameRate).toInt();

  void resetState() {
    encoder.resetState();
    decoder.resetState();
    downsample?.resetState();
    upsample?.resetState();
    for (final c in encoderCache) {
      c.reset();
    }
    for (final c in decoderCache) {
      c.reset();
    }
  }

  /// Full-sequence decode of a latent `[B, dimension, T]` to audio.
  MlxArray decodeFromLatent(MlxArray latent) {
    decoder.resetState();
    for (final c in decoderCache) {
      c.reset();
    }
    upsample?.resetState();

    final emb = _toEncoderFrameRate(latent);
    final proj = decoderTransformer(emb, decoderCache)[0];
    if (!identical(emb, latent)) emb.dispose();
    final out = decoder(proj);
    proj.dispose();
    return out;
  }

  /// Streaming decode of a single latent chunk `[B, dimension, T]` to audio,
  /// advancing the decoder caches + conv/overlap-add state.
  MlxArray decodeStep(MlxArray latent) {
    final emb = _toEncoderFrameRateStep(latent);
    final proj = decoderTransformer(emb, decoderCache)[0];
    if (!identical(emb, latent)) emb.dispose();
    final out = decoder.step(proj);
    proj.dispose();
    return out;
  }

  MlxArray _toEncoderFrameRate(MlxArray x) => upsample == null ? x : upsample!(x);

  MlxArray _toEncoderFrameRateStep(MlxArray x) =>
      upsample == null ? x : upsample!.step(x);
}
