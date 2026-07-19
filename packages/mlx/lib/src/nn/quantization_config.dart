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

/// Reads the quantization block from a parsed `config.json` [json], returning a
/// [PerLayerQuantization] or `null` when the model is not quantized.
///
/// Accepts both key spellings the checkpoints ship: the mlx-whisper / NeMo
/// `quantization` object and the HuggingFace `quantization_config` alias (the
/// Swift's Cohere pattern). Either compact — `{group_size, bits}` only, a global
/// affine default with no per-layer entries — or interleaved (a global default
/// plus per-layer overrides / `false` skips), both handled by
/// [PerLayerQuantization.fromJson]. A block missing both `group_size` and `bits`
/// (and carrying no per-layer entries) yields a `null`-default
/// [PerLayerQuantization], i.e. nothing is quantized.
PerLayerQuantization? parseQuantization(Map<String, Object?> json) {
  final block = json['quantization'] ?? json['quantization_config'];
  if (block is! Map) return null;
  return PerLayerQuantization.fromJson(block.cast<String, Object?>());
}

/// Construction-time quantization selector: threaded into model constructors so
/// each dense/embedding layer is built as EITHER its float or its quantized kind
/// up front, exactly as the checkpoint stored it — the port's alternative to the
/// Swift/python post-construction `quantize(model:)` registry swap.
///
/// Why construction-time and not a swap: this port's layers hold typed
/// [LinearLike]/[EmbeddingLike] fields; a post-hoc swap of the module registry
/// would leave those references pointing at the discarded float layer. Deciding
/// at construction keeps the same observable semantics (identical gate, identical
/// per-layer resolution) with no stale references.
///
/// The gate mirrors the Swift 1:1: a layer at dotted [path] is quantized iff
/// (1) a config is present, (2) `"<path>.scales"` is a key in the loaded weights
/// (captured in [scalesKeys]), and (3) [PerLayerQuantization.resolveFor] yields a
/// [Quantization] for it (a per-layer `false` or a `null` global default skips).
/// Layers that are neither dense nor embedding never call in here and stay float.
class QuantizationContext {
  const QuantizationContext({
    this.config,
    this.scalesKeys = const <String>{},
  });

  /// The parsed quantization config, or `null` for a plain (float) load.
  final PerLayerQuantization? config;

  /// The set of layer paths `P` for which `"P.scales"` is present in the loaded
  /// (sanitized) checkpoint — the Swift `sanitized["\(path).scales"] != nil`
  /// gate, precomputed.
  final Set<String> scalesKeys;

  /// The no-op context: no config, so every layer is built float. This is the
  /// default threaded through constructors, keeping a non-quantized load
  /// byte-for-byte unchanged.
  static const QuantizationContext none = QuantizationContext();

  /// Whether this context can quantize anything (a config is present).
  bool get isActive => config != null;

  /// Builds a context from the sanitized [weights] map: [scalesKeys] is every
  /// `P` such that `"P.scales"` is a key. [config] is the parsed quantization
  /// block (`null` → an inactive context).
  factory QuantizationContext.fromWeights(
    Map<String, MlxArray> weights, {
    PerLayerQuantization? config,
  }) {
    const suffix = '.scales';
    final keys = <String>{
      for (final k in weights.keys)
        if (k.endsWith(suffix)) k.substring(0, k.length - suffix.length),
    };
    return QuantizationContext(config: config, scalesKeys: keys);
  }

  /// The [Quantization] to apply at [path], or `null` to build a float layer.
  Quantization? resolve(String path) {
    final cfg = config;
    if (cfg == null || !scalesKeys.contains(path)) return null;
    return cfg.resolveFor(path);
  }

  /// Builds the dense layer at [path]: a [QuantizedLinear] when [resolve] gates
  /// it on, else a float [Linear]. Dimensions match [Linear]'s `(inDims,
  /// outDims)` argument order.
  LinearLike makeLinear(
    String path,
    int inDims,
    int outDims, {
    bool bias = true,
  }) {
    final q = resolve(path);
    if (q == null) return Linear(inDims, outDims, bias: bias);
    return QuantizedLinear(inDims, outDims,
        bias: bias, groupSize: q.groupSize, bits: q.bits);
  }

  /// Builds the embedding at [path]: a [QuantizedEmbedding] when [resolve] gates
  /// it on, else a float [Embedding].
  EmbeddingLike makeEmbedding(String path, int numEmbeddings, int dims) {
    final q = resolve(path);
    if (q == null) return Embedding(numEmbeddings, dims);
    return QuantizedEmbedding(numEmbeddings, dims,
        groupSize: q.groupSize, bits: q.bits);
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
