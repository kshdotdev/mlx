import '../core/array.dart';

/// Base class for neural-network modules.
///
/// A module owns an ordered registry of named parameters ([MlxArray]s) and
/// named child modules. Registration is keyed by **checkpoint names** — the
/// dotted paths produced by [parameters] match the flat keys of an
/// MLX-converted safetensors checkpoint 1:1 (this is the whole point of the
/// design; it replaces Swift's `@ModuleInfo`). List children are keyed
/// `name.0`, `name.1`, ... exactly as `mlx.utils.tree_flatten` names them.
///
/// Subclasses register in their constructor body:
/// ```dart
/// class Linear extends Module {
///   Linear(int inDims, int outDims, {bool bias = true}) {
///     param('weight', zeros([outDims, inDims]));
///     if (bias) param('bias', zeros([outDims]));
///   }
///   MlxArray call(MlxArray x) => matmul(x, paramOf('weight')!.transposed());
/// }
/// ```
/// and read parameters back with [paramOf] at call time (never cache the value
/// returned by [param], since [update] replaces it).
abstract class Module {
  // A single insertion-ordered registry holds parameters (MlxArray) and child
  // modules (Module) interleaved, so parameters() emits keys in true
  // registration order regardless of how params and children are interleaved.
  final Map<String, Object> _registry = <String, Object>{};

  /// Registers parameter [name] with its [initial] value and returns [initial].
  ///
  /// Register optional parameters (e.g. bias) only when present so [update]'s
  /// strictness stays exact.
  MlxArray param(String name, MlxArray initial) {
    _registry[name] = initial;
    return initial;
  }

  /// Registers child module [m] under [name] and returns it.
  T child<T extends Module>(String name, T m) {
    _registry[name] = m;
    return m;
  }

  /// Registers each module in [ms] as a list child under keys `name.0`,
  /// `name.1`, ... and returns the list unchanged.
  List<T> children<T extends Module>(String name, List<T> ms) {
    for (var i = 0; i < ms.length; i++) {
      _registry['$name.$i'] = ms[i];
    }
    return ms;
  }

  /// The current value of the locally-registered parameter [name], or `null` if
  /// no such parameter is registered on this module.
  MlxArray? paramOf(String name) {
    final v = _registry[name];
    return v is MlxArray ? v : null;
  }

  /// The locally-registered child module [name], or `null`.
  Module? childOf(String name) {
    final v = _registry[name];
    return v is Module ? v : null;
  }

  /// A flat map from dotted parameter path to its current [MlxArray], in
  /// registration order. With a [prefix] every key is prefixed `prefix.<key>`.
  Map<String, MlxArray> parameters([String prefix = '']) {
    final out = <String, MlxArray>{};
    _collect(prefix, (key, ref) => out[key] = ref.value);
    return out;
  }

  void _collect(String prefix, void Function(String key, _ParamRef ref) emit) {
    for (final entry in _registry.entries) {
      final key = prefix.isEmpty ? entry.key : '$prefix.${entry.key}';
      final value = entry.value;
      if (value is MlxArray) {
        emit(key, _ParamRef(this, entry.key));
      } else if (value is Module) {
        value._collect(key, emit);
      }
    }
  }

  /// A flat map from dotted path to every **leaf module** in the subtree — a
  /// module that registers no child modules of its own (only parameters).
  ///
  /// Ports Swift MLXNN's `leafModules()` (the `isLeafModuleNoChildren` filter):
  /// it recurses through container modules and stops at the modules that hold
  /// weights (Linear, Embedding, LayerNorm, ...). Keys are the same dotted paths
  /// [parameters] uses, including list-child indices (`blocks.0.lin1`). The root
  /// itself is never included (it is `this`, not a descendant). This is what
  /// [quantizeModel] walks to decide which leaves to swap.
  Map<String, Module> leafModules() {
    final out = <String, Module>{};
    _collectLeafModules('', out);
    return out;
  }

  void _collectLeafModules(String prefix, Map<String, Module> out) {
    for (final entry in _registry.entries) {
      final value = entry.value;
      if (value is! Module) continue;
      final key = prefix.isEmpty ? entry.key : '$prefix.${entry.key}';
      if (value._hasChildModules) {
        value._collectLeafModules(key, out);
      } else {
        out[key] = value;
      }
    }
  }

  bool get _hasChildModules => _registry.values.any((v) => v is Module);

  /// Replaces the child module registered at the dotted [path] with
  /// [replacement], preserving registration order.
  ///
  /// Navigates by longest-registry-key match so list-child index paths
  /// (`blocks.0` / `blocks.0.lin1`) resolve even though [children] stores them
  /// as single dotted keys. Throws [ArgumentError] if [path] names no child
  /// module. This is the structural half of the quantize-before-load flow: it
  /// swaps `Linear`→`QuantizedLinear` in place BEFORE weights are bound, so a
  /// subsequent strict [update] binds the packed keys.
  void replaceModule(String path, Module replacement) {
    final located = _locate(path);
    if (located == null) {
      throw ArgumentError("replaceModule: no child module at '$path'.");
    }
    final (owner, localKey) = located;
    owner._registry[localKey] = replacement;
  }

  /// Resolves [path] to the `(owner, localKey)` of the child **module** it
  /// names, or `null` if it names nothing or names a parameter. Registry keys
  /// may themselves contain dots (list children), so the longest matching key
  /// wins at each level.
  (Module, String)? _locate(String path) {
    String? best;
    for (final key in _registry.keys) {
      if (path == key || path.startsWith('$key.')) {
        if (best == null || key.length > best.length) best = key;
      }
    }
    if (best == null) return null;
    if (best == path) {
      return _registry[best] is Module ? (this, best) : null;
    }
    final child = _registry[best];
    if (child is! Module) return null;
    return child._locate(path.substring(best.length + 1));
  }

  /// Assigns leaf parameters from [flat] (dotted-path keyed) into this tree.
  ///
  /// When [strict] (the default) both sets of anomalies are reported together
  /// in a single error: **missing** keys (registered here but absent from
  /// [flat]) and **unexpected** keys (present in [flat] but matching no
  /// registered parameter). When not strict, unexpected keys are ignored but
  /// missing keys are still an error.
  ///
  /// A shape mismatch on any assigned key throws naming the key, the expected
  /// (registered) shape, and the shape actually supplied. Dtype is assigned
  /// as-given (models cast after loading).
  void update(Map<String, MlxArray> flat, {bool strict = true}) {
    final refs = <String, _ParamRef>{};
    _collect('', (key, ref) => refs[key] = ref);

    final missing = <String>[
      for (final key in refs.keys)
        if (!flat.containsKey(key)) key,
    ]..sort();
    final unexpected = <String>[
      for (final key in flat.keys)
        if (!refs.containsKey(key)) key,
    ]..sort();

    if (missing.isNotEmpty || (strict && unexpected.isNotEmpty)) {
      final parts = <String>[];
      if (missing.isNotEmpty) {
        parts.add('missing ${missing.length} key(s) $missing');
      }
      if (strict && unexpected.isNotEmpty) {
        parts.add('unexpected ${unexpected.length} key(s) $unexpected');
      }
      throw ArgumentError('Module.update failed: ${parts.join('; ')}.');
    }

    for (final entry in refs.entries) {
      final incoming = flat[entry.key]!;
      final expected = entry.value.value.shape;
      final got = incoming.shape;
      if (!_shapeEquals(expected, got)) {
        throw ArgumentError(
          "Module.update: shape mismatch for '${entry.key}': "
          'expected $expected, got $got.',
        );
      }
      entry.value.assign(incoming);
    }
  }

  static bool _shapeEquals(List<int> a, List<int> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }
}

/// A resolved reference to a leaf parameter: the owning module plus the local
/// (undotted) name, so [update] can rebind it in place.
class _ParamRef {
  _ParamRef(this._owner, this._name);

  final Module _owner;
  final String _name;

  MlxArray get value => _owner._registry[_name]! as MlxArray;

  void assign(MlxArray v) => _owner._registry[_name] = v;
}
