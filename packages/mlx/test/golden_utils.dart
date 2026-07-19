import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

/// Locates `test/goldens/<subdir>`, whether `dart test` runs from `packages/mlx`
/// or from the repo root. [subdir] is `ops` (op goldens) or `layers` (nn layer
/// goldens).
String _goldensDir(String subdir) {
  for (final rel in [
    'test/goldens/$subdir',
    'packages/mlx/test/goldens/$subdir',
  ]) {
    if (Directory(rel).existsSync()) return rel;
  }
  throw StateError(
    'Could not find test/goldens/$subdir from ${Directory.current.path}. '
    'Regenerate with tools/oracle/gen_op_goldens.py or gen_layer_goldens.py.',
  );
}

/// A single golden case: the tensors from `<name>.safetensors` plus the params
/// and tolerances from `<name>.json`.
class GoldenCase {
  GoldenCase._(this.name, this.tensors, this._meta);

  final String name;
  final Map<String, MlxArray> tensors;
  final Map<String, Object?> _meta;

  /// Loads the golden case [name] (without extension) from `test/goldens/ops`
  /// by default, or another [subdir] (e.g. `layers`).
  static GoldenCase load(String name, {String subdir = 'ops'}) {
    final dir = _goldensDir(subdir);
    final tensors = loadSafetensors('$dir/$name.safetensors');
    final metaText = File('$dir/$name.json').readAsStringSync();
    final meta = (jsonDecode(metaText) as Map).cast<String, Object?>();
    return GoldenCase._(name, tensors, meta);
  }

  /// The op name recorded in the sidecar.
  String get op => _meta['op']! as String;

  /// Absolute tolerance for [expectAllClose].
  double get atol => (_meta['atol']! as num).toDouble();

  /// Relative tolerance for [expectAllClose].
  double get rtol => (_meta['rtol']! as num).toDouble();

  Map<String, Object?> get _params =>
      (_meta['params']! as Map).cast<String, Object?>();

  /// Positional input `in_<i>`.
  MlxArray input(int i) => tensors['in_$i']!;

  /// Positional output `out_<i>`.
  MlxArray output(int i) => tensors['out_$i']!;

  /// A named tensor (e.g. `out_real`).
  MlxArray named(String key) => tensors[key]!;

  int intParam(String key) => (_params[key]! as num).toInt();
  double doubleParam(String key) => (_params[key]! as num).toDouble();
  bool boolParam(String key) => _params[key]! as bool;
  List<int> intList(String key) =>
      (_params[key]! as List).map((Object? e) => (e! as num).toInt()).toList();
  List<String> stringList(String key) =>
      (_params[key]! as List).map((Object? e) => e! as String).toList();

  /// Disposes every loaded tensor.
  void dispose() {
    for (final t in tensors.values) {
      t.dispose();
    }
  }
}

/// Asserts two uint32 arrays are bit-for-bit identical (same shape + values).
///
/// Used for `quantize`'s packed weight: affine packing is deterministic, so the
/// Dart port must reproduce python's packed uint32 exactly.
void expectUint32Equal(MlxArray actual, MlxArray expected) {
  expect(actual.shape, equals(expected.shape),
      reason: 'shape mismatch: actual ${actual.shape} vs '
          'expected ${expected.shape}');
  final a = actual.toUint32List();
  final e = expected.toUint32List();
  var firstBad = -1;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != e[i]) {
      firstBad = i;
      break;
    }
  }
  if (firstBad >= 0) {
    fail('packed uint32 mismatch at [$firstBad]: '
        'actual=0x${a[firstBad].toRadixString(16)} '
        'expected=0x${e[firstBad].toRadixString(16)} '
        'over ${a.length} elements.');
  }
}

Float32List _toF32(MlxArray x) {
  if (x.dtype == DType.float32) return x.toFloat32List();
  final c = x.astype(DType.float32);
  try {
    return c.toFloat32List();
  } finally {
    c.dispose();
  }
}

/// Asserts [actual] ≈ [expected]: identical shape, then elementwise
/// `|a - e| <= atol + rtol * |e|`.
///
/// The shape is checked first (so a permuted/reshaped result cannot pass on
/// flattened values alone). Both are read back through float32. On value failure
/// reports the first offending index (with values and the tolerance there) and
/// the max absolute difference.
void expectAllClose(
  MlxArray actual,
  MlxArray expected, {
  double atol = 1e-5,
  double rtol = 1e-5,
}) {
  expect(actual.shape, equals(expected.shape),
      reason: 'shape mismatch: actual ${actual.shape} vs '
          'expected ${expected.shape}');
  final a = _toF32(actual);
  final e = _toF32(expected);
  expect(a.length, e.length,
      reason: 'length mismatch: actual ${a.length} vs expected ${e.length}');

  var maxDiff = 0.0;
  var firstBad = -1;
  for (var i = 0; i < a.length; i++) {
    final diff = (a[i] - e[i]).abs();
    if (diff > maxDiff) maxDiff = diff;
    final tol = atol + rtol * e[i].abs();
    if (diff > tol && firstBad < 0) firstBad = i;
  }
  if (firstBad >= 0) {
    final tol = atol + rtol * e[firstBad].abs();
    fail('allClose failed at index [$firstBad]: '
        'actual=${a[firstBad]} expected=${e[firstBad]} '
        '(|diff|=${(a[firstBad] - e[firstBad]).abs()} > tol=$tol); '
        'maxAbsDiff=$maxDiff over ${a.length} elements '
        '(atol=$atol, rtol=$rtol).');
  }
}
