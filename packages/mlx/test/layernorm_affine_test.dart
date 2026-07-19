import 'dart:typed_data';
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// The Mimi transformer uses non-affine LayerNorm only via its affine form
/// (eps 1e-5), but the layer must also support `affine: false` with a
/// per-instance eps — confirm both here.
void main() {
  test('affine: false registers no parameters', () {
    final ln = LayerNorm(4, eps: 1e-6, affine: false);
    expect(ln.parameters(), isEmpty);
  });

  test('affine: false normalizes over the last axis with per-instance eps', () {
    final ln = LayerNorm(4, eps: 1e-6, affine: false);
    final x = MlxArray.fromFloat32(
        Float32List.fromList(<double>[1, 2, 3, 4]), <int>[1, 4]);
    final y = ln(x);
    // mean 2.5, var 1.25 -> (x-2.5)/sqrt(1.25+1e-6).
    final expected = MlxArray.fromFloat32(
        Float32List.fromList(
            <double>[-1.3416407, -0.44721353, 0.44721353, 1.3416407]),
        <int>[1, 4]);
    expectAllClose(y, expected, atol: 1e-4);
    x.dispose();
    y.dispose();
    expected.dispose();
  });

  test('affine LayerNorm keeps weight and bias params', () {
    final ln = LayerNorm(8, eps: 1e-5);
    final keys = ln.parameters().keys.toList()..sort();
    expect(keys, <String>['bias', 'weight']);
  });
}
