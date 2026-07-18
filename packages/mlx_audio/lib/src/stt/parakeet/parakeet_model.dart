/// Parakeet-TDT model shell: preprocess + encoder + predict/joint networks,
/// checkpoint loading, and `encode`.
///
/// Dart port of the `ParakeetModel.swift` loading path (`fromDirectory`,
/// `remapKey`, `sanitize`, the post-load dtype cast) for the TDT variant only.
/// The TDT greedy decode loop (`decodeTDTSerial`/`tdtStep`) is Phase 6 and is
/// deliberately NOT ported here.
///
/// `fromDirectory` parses a scrubbed NeMo `config.json`, merges every
/// `*.safetensors` shard, remaps the raw checkpoint keys to this port's
/// registered names, strict-updates the module tree, then casts float params to
/// [computeDtype]. The remap is the whole point: real NeMo checkpoints store the
/// subsampling stack as a flat `encoder.pre_encode.conv.N` list and the joint
/// output linear as `joint.joint_net.2.*`, which must be rewritten to
/// `conv0`/`depthwise_layers.N`/`pointwise_layers.N` and `joint.joint_net.*`.
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import 'nemo_layers.dart';
import 'parakeet_audio.dart';
import 'parakeet_conformer.dart';
import 'parakeet_config.dart';

/// The output of [ParakeetTdtModel.encode]: encoder features `[1, T', D]` and
/// the (subsampled) valid length `[1]` (int32). Call [dispose] when done.
class EncodeResult {
  EncodeResult(this.encoded, this.length);

  final MlxArray encoded;
  final MlxArray length;

  void dispose() {
    encoded.dispose();
    length.dispose();
  }
}

/// A Parakeet-TDT model: log-mel preprocess → Conformer encoder → RNN-T predict
/// + joint networks. Construct via [fromDirectory].
class ParakeetTdtModel extends Module {
  ParakeetTdtModel._(ParakeetTdtConfig config, this.computeDtype)
      : preprocessConfig = config.preprocessor,
        encoderConfig = config.encoder,
        vocabulary = config.joint.vocabulary,
        durations = config.decoding.durations,
        maxSymbols = config.decoding.greedy?.maxSymbols,
        blankTokenId = config.joint.vocabulary.length {
    child('encoder', ConformerEncoder(config.encoder));
    child('decoder', PredictNetwork(config.decoder));
    final joint = child('joint', JointNetwork(config.joint));

    // blankTokenId = vocabulary.count (NeMo convention); num_classes must agree.
    if (config.joint.numClasses != vocabulary.length) {
      throw ParakeetConfigException(
        'Parakeet joint num_classes (${config.joint.numClasses}) must equal the '
        'vocabulary size (${vocabulary.length}).',
      );
    }
    // TDT: the joint carries one extra output per duration bin.
    if (config.joint.numExtraOutputs != durations.length) {
      throw ParakeetConfigException(
        'Parakeet joint num_extra_outputs (${config.joint.numExtraOutputs}) must '
        'equal the TDT duration count (${durations.length}).',
      );
    }
    final expectedJointOut = vocabulary.length + 1 + durations.length;
    if (joint.numClasses != expectedJointOut) {
      throw ParakeetConfigException(
        'Parakeet joint output dim (${joint.numClasses}) must equal '
        'vocab + 1 + durations (= $expectedJointOut).',
      );
    }
  }

  final PreprocessConfig preprocessConfig;
  final EncoderConfig encoderConfig;
  final List<String> vocabulary;
  final List<int> durations;
  final int? maxSymbols;

  /// The blank token id (`vocabulary.count`), also the predict-net pad row.
  final int blankTokenId;

  /// Compute dtype applied to float params after load and to encoder features.
  final DType computeDtype;

  ConformerEncoder get encoder => childOf('encoder')! as ConformerEncoder;
  PredictNetwork get predictNetwork => childOf('decoder')! as PredictNetwork;
  JointNetwork get jointNetwork => childOf('joint')! as JointNetwork;

  /// Loads a TDT model from [dir] (`config.json` + one or more `*.safetensors`).
  ///
  /// Float params are cast to [computeDtype] after the strict update (a bf16
  /// checkpoint becomes f32 by default). Throws if the strict update finds any
  /// missing or unexpected key — i.e. if the remap does not fully reconcile the
  /// checkpoint keys with the registered names.
  static Future<ParakeetTdtModel> fromDirectory(
    Directory dir, {
    DType computeDtype = DType.float32,
  }) async {
    final configText =
        await File('${dir.path}/config.json').readAsString();
    final config = ParakeetTdtConfig.parse(configText);
    final model = ParakeetTdtModel._(config, computeDtype);

    // Merge every *.safetensors shard (later shards win on key collision).
    final shards = dir
        .listSync()
        .whereType<File>()
        .where((f) => f.path.endsWith('.safetensors'))
        .toList()
      ..sort((a, b) => a.path.compareTo(b.path));
    if (shards.isEmpty) {
      throw ParakeetConfigException(
        'No .safetensors weights found in ${dir.path}.',
      );
    }
    final weights = <String, MlxArray>{};
    for (final shard in shards) {
      weights.addAll(loadSafetensors(shard.path));
    }

    // Remap raw checkpoint keys to registered names; drop filtered keys.
    final sanitized = <String, MlxArray>{};
    for (final entry in weights.entries) {
      final remapped = remapKey(entry.key);
      if (remapped == null) {
        entry.value.dispose();
        continue;
      }
      sanitized[remapped] = entry.value;
    }

    model.update(sanitized, strict: true);

    // Cast float params to computeDtype (bf16 checkpoint -> f32). Non-float
    // params (e.g. packed quantized) and already-matching params pass through.
    final casted = <String, MlxArray>{};
    model.parameters().forEach((key, value) {
      if (_isFloat(value.dtype) && value.dtype != computeDtype) {
        casted[key] = value.astype(computeDtype);
      } else {
        casted[key] = value;
      }
    });
    model.update(casted, strict: true);

    return model;
  }

  /// Encodes mono 16 kHz [audio16k] into encoder features `[1, T', D]` and the
  /// subsampled valid length. Disposes all intermediates.
  EncodeResult encode(Float32List audio16k) {
    final mel = parakeetLogMel(audio16k, preprocessConfig);
    final melCast = mel.astype(computeDtype);
    mel.dispose();
    final (encoded, length) = encoder(melCast);
    melCast.dispose();
    return EncodeResult(encoded, length);
  }

  static bool _isFloat(DType d) =>
      d == DType.float16 ||
      d == DType.float32 ||
      d == DType.float64 ||
      d == DType.bfloat16;

  /// Rewrites a raw NeMo checkpoint key to this port's registered name, or
  /// returns null to drop it. Port of `ParakeetModel.remapKey` for the TDT
  /// variant.
  ///
  /// Diff vs the Swift: the Swift also renames `.pos_bias_u`→`.posBiasU` and
  /// `.pos_bias_v`→`.posBiasV` to serve its camelCase `@ModuleInfo` names. This
  /// port registers the checkpoint-native snake_case `pos_bias_u`/`pos_bias_v`
  /// (see nemo_attention.dart), so that rule is intentionally omitted. The
  /// CTC-only `decoder.`→`ctc_decoder.` rule is also omitted (TDT-only loader).
  static String? remapKey(String key) {
    var newKey = key;

    // ConvASRDecoder list index -> single module path (CTC head; no-op for TDT).
    newKey = newKey.replaceAll('.decoder_layers.0.', '.decoder_layers.');

    // Joint net output linear is index 2 in the source list.
    newKey = newKey.replaceAll('joint.joint_net.2.', 'joint.joint_net.');

    // DwStridingSubsampling flat conv list:
    //   conv.0        -> conv0
    //   conv.(2 + 3n) -> depthwise_layers.n
    //   conv.(3 + 3n) -> pointwise_layers.n
    //   conv.(4 + 3n) -> ReLU placeholders (no params) -> skip if present.
    final converted = _remapPreEncodeConvListKey(newKey);
    if (converted != null) {
      newKey = converted;
    } else if (_shouldSkipPreEncodeConvListKey(newKey)) {
      return null;
    }

    return newKey;
  }

  static String? _remapPreEncodeConvListKey(String key) {
    final pieces = key.split('.');
    if (pieces.length < 5) return null;
    if (pieces[0] != 'encoder' ||
        pieces[1] != 'pre_encode' ||
        pieces[2] != 'conv') {
      return null;
    }
    final rawIndex = int.tryParse(pieces[3]);
    if (rawIndex == null) return null;

    final suffix = pieces.sublist(4).join('.');

    if (rawIndex == 0) {
      return 'encoder.pre_encode.conv0.$suffix';
    }
    if (rawIndex < 2) return null;

    final shifted = rawIndex - 2;
    final block = shifted ~/ 3;
    final mod = shifted % 3;

    if (mod == 0) {
      return 'encoder.pre_encode.depthwise_layers.$block.$suffix';
    }
    if (mod == 1) {
      return 'encoder.pre_encode.pointwise_layers.$block.$suffix';
    }
    return null;
  }

  static bool _shouldSkipPreEncodeConvListKey(String key) {
    final pieces = key.split('.');
    if (pieces.length < 5) return false;
    if (pieces[0] != 'encoder' ||
        pieces[1] != 'pre_encode' ||
        pieces[2] != 'conv') {
      return false;
    }
    final rawIndex = int.tryParse(pieces[3]);
    if (rawIndex == null || rawIndex < 2) return false;
    final shifted = rawIndex - 2;
    return shifted % 3 == 2;
  }
}
