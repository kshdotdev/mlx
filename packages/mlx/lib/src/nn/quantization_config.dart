import '../core/array.dart';
import '../core/dtype.dart';
import 'embedding.dart';
import 'linear.dart';
import 'module.dart';
import 'quantized.dart';

/// Group-wise affine quantization parameters for a layer — the port of Swift
/// `BaseConfiguration.Quantization`.
class Quantization {
  const Quantization({
    required this.groupSize,
    required this.bits,
    this.mode = 'affine',
  });

  /// Number of weights sharing one scale/bias.
  final int groupSize;

  /// Packed bit width (4 or 8).
  final int bits;

  /// Quantization mode. Defaults to `"affine"` (the only mode mlx dereferences).
  final String mode;

  /// Parses `{group_size, bits, mode?}` (mode defaults to `"affine"`).
  factory Quantization.fromJson(Map<String, Object?> json) => Quantization(
        groupSize: (json['group_size']! as num).toInt(),
        bits: (json['bits']! as num).toInt(),
        mode: (json['mode'] as String?) ?? 'affine',
      );
}

/// Per-layer (mixed-precision) quantization, ported from Swift
/// `PerLayerQuantization` + the interleaved `QuantizationContainer` decoding.
///
/// [resolveFor] applies the Swift precedence: an explicit per-layer entry wins
/// (a nested object → its [Quantization]; a `false` → skip, i.e. `null`);
/// otherwise the global [defaultQuantization] (which may itself be `null`).
class PerLayerQuantization {
  const PerLayerQuantization({
    this.defaultQuantization,
    this.perLayer = const <String, Quantization?>{},
  });

  /// Fallback for any layer not named in [perLayer].
  final Quantization? defaultQuantization;

  /// Explicit per-layer settings. A `null` value means "skip this layer" (the
  /// config's `false`), distinct from a layer being absent.
  final Map<String, Quantization?> perLayer;

  /// The keys of the interleaved `quantization` object that are NOT layer paths.
  static const _reservedKeys = <String>{
    'group_size',
    'bits',
    'mode',
    'quant_method',
    'linear_class',
    'quantization_mode',
  };

  /// Parses the interleaved `quantization` object from `config.json`: the
  /// top-level `group_size`/`bits`/`mode` form the global default; every other
  /// key is a layer path mapping either to a nested [Quantization] object or to
  /// `false` (→ skip). Reserved non-layer keys are ignored.
  factory PerLayerQuantization.fromJson(Map<String, Object?> json) {
    final hasGlobal =
        json.containsKey('group_size') && json.containsKey('bits');
    final defaultQ = hasGlobal ? Quantization.fromJson(json) : null;

    final perLayer = <String, Quantization?>{};
    for (final entry in json.entries) {
      if (_reservedKeys.contains(entry.key)) continue;
      final value = entry.value;
      if (value is bool) {
        if (!value) perLayer[entry.key] = null; // false -> skip
        // `true` carries no parameters; treated as "use default" (not stored).
      } else if (value is Map) {
        perLayer[entry.key] =
            Quantization.fromJson(value.cast<String, Object?>());
      }
    }
    return PerLayerQuantization(
        defaultQuantization: defaultQ, perLayer: perLayer);
  }

  /// The [Quantization] to apply to [layerPath], or `null` to skip it.
  Quantization? resolveFor(String layerPath) {
    if (perLayer.containsKey(layerPath)) return perLayer[layerPath];
    return defaultQuantization;
  }
}

/// Structurally quantizes [model] in place: walks [Module.leafModules] and, for
/// each [Linear]/[Embedding] leaf where [filter] returns a non-null
/// [Quantization], swaps it for a [QuantizedLinear]/[QuantizedEmbedding] sized
/// from the leaf's dimensions.
///
/// This runs BEFORE weights are bound (the Swift/python flow): the replacements
/// are fresh placeholders (float weights are NOT quantized here), so a
/// subsequent strict [Module.update] binds the packed checkpoint keys. Leaves
/// that are neither Linear nor Embedding, already-quantized leaves, and leaves
/// for which [filter] returns `null` are left untouched.
void quantizeModel(
  Module model,
  Quantization? Function(String path, Module m) filter,
) {
  // Snapshot first: replaceModule mutates registries as we go.
  final leaves = model.leafModules();
  for (final entry in leaves.entries) {
    final path = entry.key;
    final m = entry.value;
    final q = filter(path, m);
    if (q == null) continue;

    Module? replacement;
    if (m is QuantizedLinear || m is QuantizedEmbedding) {
      continue; // already quantized
    } else if (m is Linear) {
      final w = m.paramOf('weight')!;
      replacement = QuantizedLinear(
        w.shape[1],
        w.shape[0],
        bias: m.paramOf('bias') != null,
        groupSize: q.groupSize,
        bits: q.bits,
      );
    } else if (m is Embedding) {
      final w = m.paramOf('weight')!;
      replacement = QuantizedEmbedding(
        w.shape[0],
        w.shape[1],
        groupSize: q.groupSize,
        bits: q.bits,
      );
    }
    if (replacement != null) model.replaceModule(path, replacement);
  }
}

/// Validates the quantization invariants of a checkpoint [weights] map before
/// it is bound (the Cohere-style pre-bind check usable by loaders).
///
/// Throws [ArgumentError] listing every violation:
///  * a `.scales`/`.biases` entry with no sibling `.weight`;
///  * a packed (non-float-dtype) `.weight` with no sibling `.scales`;
///  * `.biases` whose shape differs from its `.scales`.
void validateQuantizedWeights(Map<String, MlxArray> weights) {
  const floatDtypes = <DType>{
    DType.float16,
    DType.float32,
    DType.float64,
    DType.bfloat16,
  };
  final problems = <String>[];

  String? prefixFor(String key, String suffix) =>
      key.endsWith(suffix) ? key.substring(0, key.length - suffix.length) : null;

  for (final entry in weights.entries) {
    final key = entry.key;

    // .scales / .biases must have a sibling .weight.
    for (final suffix in const ['.scales', '.biases']) {
      final prefix = prefixFor(key, suffix);
      if (prefix != null && !weights.containsKey('$prefix.weight')) {
        problems.add("'$key' has no companion '$prefix.weight'.");
      }
    }

    // .biases shape must match .scales shape.
    final biasPrefix = prefixFor(key, '.biases');
    if (biasPrefix != null) {
      final scales = weights['$biasPrefix.scales'];
      if (scales != null && !_shapeEquals(entry.value.shape, scales.shape)) {
        problems.add("'$key' shape ${entry.value.shape} != "
            "'$biasPrefix.scales' shape ${scales.shape}.");
      }
    }

    // A packed (non-float) .weight needs a .scales companion.
    final weightPrefix = prefixFor(key, '.weight');
    if (weightPrefix != null &&
        !floatDtypes.contains(entry.value.dtype) &&
        !weights.containsKey('$weightPrefix.scales')) {
      problems.add(
          "packed weight '$key' (${entry.value.dtype.name}) has no companion "
          "'$weightPrefix.scales'.");
    }
  }

  if (problems.isNotEmpty) {
    throw ArgumentError(
        'validateQuantizedWeights failed: ${problems.join(' ')}');
  }
}

bool _shapeEquals(List<int> a, List<int> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}
