// Copied from packages/mlx/test/golden_utils.dart (golden_utils lives under the
// mlx package's test/ dir and is not importable across packages). Keep the two
// in sync manually. Origin: packages/mlx/test/golden_utils.dart.
//
// Difference from the origin: the default golden subdir is `dsp` and the search
// paths point at packages/mlx_audio/test/goldens.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

/// Locates `test/goldens/<subdir>`, whether `dart test` runs from
/// `packages/mlx_audio` or from the repo root.
String _goldensDir(String subdir) {
  for (final rel in [
    'test/goldens/$subdir',
    'packages/mlx_audio/test/goldens/$subdir',
  ]) {
    if (Directory(rel).existsSync()) return rel;
  }
  throw StateError(
    'Could not find test/goldens/$subdir from ${Directory.current.path}. '
    'Regenerate with tools/oracle/gen_dsp_goldens.py.',
  );
}

/// Locates `test/fixtures`, whether `dart test` runs from `packages/mlx_audio`
/// or from the repo root.
String fixturePath(String name) {
  for (final rel in [
    'test/fixtures/$name',
    'packages/mlx_audio/test/fixtures/$name',
  ]) {
    if (File(rel).existsSync()) return rel;
  }
  throw StateError(
    'Could not find test/fixtures/$name from ${Directory.current.path}.',
  );
}

/// A single golden case: the tensors from `<name>.safetensors` plus the params
/// and tolerances from `<name>.json`.
class GoldenCase {
  GoldenCase._(this.name, this.tensors, this._meta);

  final String name;
  final Map<String, MlxArray> tensors;
  final Map<String, Object?> _meta;

  /// Loads the golden case [name] (without extension) from `test/goldens/dsp`
  /// by default, or another [subdir].
  static GoldenCase load(String name, {String subdir = 'dsp'}) {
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

  Map<String, Object?> get params =>
      (_meta['params']! as Map).cast<String, Object?>();

  /// Positional input `in_<i>`.
  MlxArray input(int i) => tensors['in_$i']!;

  /// Positional output `out_<i>`.
  MlxArray output(int i) => tensors['out_$i']!;

  /// A named tensor (e.g. `out_real`).
  MlxArray named(String key) => tensors[key]!;

  int intParam(String key) => (params[key]! as num).toInt();
  double doubleParam(String key) => (params[key]! as num).toDouble();
  bool boolParam(String key) => params[key]! as bool;
  String stringParam(String key) => params[key]! as String;

  /// Disposes every loaded tensor.
  void dispose() {
    for (final t in tensors.values) {
      t.dispose();
    }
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
