// L1 unit tests that do not need goldens: operator/scalar promotion, slice
// semantics against hand-computed values, creation ops, error paths, and
// dispose-safety.
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

MlxArray _f32(List<double> data, [List<int>? shape]) =>
    MlxArray.fromFloat32(Float32List.fromList(data), shape);

List<double> _read(MlxArray a) {
  final f = a.asType(DType.float32);
  final out = f.toFloat32List().toList();
  f.dispose();
  return out;
}

void main() {
  group('operators with scalars', () {
    test('+ - * / and unary - promote a num to the array dtype', () {
      final a = _f32([1, 2, 3]);
      final add2 = a + 2;
      final mul2 = a * 2;
      final sub1 = a - 1;
      final div2 = a / 2;
      final neg = -a;
      expect(_read(add2), [3, 4, 5]);
      expect(_read(mul2), [2, 4, 6]);
      expect(_read(sub1), [0, 1, 2]);
      expect(_read(div2), [0.5, 1, 1.5]);
      expect(_read(neg), [-1, -2, -3]);
      for (final x in [a, add2, mul2, sub1, div2, neg]) {
        x.dispose();
      }
    });

    test('array + array is elementwise', () {
      final a = _f32([1, 2, 3]);
      final r = a + a;
      expect(_read(r), [2, 4, 6]);
      a.dispose();
      r.dispose();
    });

    test('comparison methods return a 0/1 mask', () {
      final a = _f32([1, 2, 3]);
      final gt = a.greater(2);
      final le = a.lessEqual(2);
      expect(_read(gt), [0, 0, 1]);
      expect(_read(le), [1, 1, 0]);
      a.dispose();
      gt.dispose();
      le.dispose();
    });

    test('rejects a non-numeric operand', () {
      final a = _f32([1, 2, 3]);
      expect(() => a + 'x', throwsArgumentError);
      a.dispose();
    });
  });

  group('slice / sliceAxis', () {
    // 0..19 reshaped to [4, 5].
    MlxArray grid() =>
        _f32(List<double>.generate(20, (i) => i.toDouble()), [4, 5]);

    test('full-rank strided slice matches hand-computed values', () {
      final x = grid();
      final s = x.slice(begin: [1, 0], end: [3, 5], strides: [1, 2]);
      expect(s.shape, [2, 3]);
      expect(_read(s), [5, 7, 9, 10, 12, 14]);
      x.dispose();
      s.dispose();
    });

    test('sliceAxis leaves other axes full-range', () {
      final x = grid();
      final s = x.sliceAxis(1, begin: 1, end: 4);
      expect(s.shape, [4, 3]);
      expect(_read(s), [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]);
      x.dispose();
      s.dispose();
    });
  });

  group('creation', () {
    test('zeros / ones / full', () {
      final z = zeros([2, 2]);
      final o = ones([3]);
      final f = full([2, 2], 3.5);
      expect(_read(z), [0, 0, 0, 0]);
      expect(_read(o), [1, 1, 1]);
      expect(_read(f), [3.5, 3.5, 3.5, 3.5]);
      z.dispose();
      o.dispose();
      f.dispose();
    });

    test('arange / linspace', () {
      final r = arange(0, 5);
      final l = linspace(0, 1, num: 5);
      expect(_read(r), [0, 1, 2, 3, 4]);
      expect(_read(l), [0, 0.25, 0.5, 0.75, 1]);
      r.dispose();
      l.dispose();
    });
  });

  group('rfft / irfft round-trip', () {
    test('irfft(rfft(x)) reconstructs x', () {
      final x = _f32([1, -2, 3, -4, 5, -6, 7, -8]);
      final spec = rfft(x);
      final back = irfft(spec, n: 8);
      final got = back.toFloat32List();
      final want = x.toFloat32List();
      for (var i = 0; i < 8; i++) {
        expect(got[i], closeTo(want[i], 1e-4));
      }
      x.dispose();
      spec.dispose();
      back.dispose();
    });
  });

  group('error paths', () {
    test('matmul shape mismatch throws MlxException with a message', () {
      final a = _f32([1, 2, 3, 4, 5, 6], [2, 3]);
      final b = _f32([1, 2, 3, 4, 5, 6], [2, 3]);
      expect(
        () {
          final r = matmul(a, b);
          r.toFloat32List(); // force eval to surface the error
        },
        throwsA(isA<MlxException>()
            .having((e) => e.message, 'message', isNotEmpty)),
      );
      a.dispose();
      b.dispose();
    });

    test('asStrided with an invalid (negative) dimension errors on eval', () {
      final x = _f32([1, 2, 3, 4], [4]);
      expect(
        () {
          final r = x.asStrided([2, -1], [1, 1]);
          r.toFloat32List(); // force eval to surface the error
        },
        throwsA(isA<MlxException>()),
      );
      x.dispose();
    });

    test('reshape to an incompatible size throws MlxException with a message',
        () {
      final x = _f32([1, 2, 3, 4], [4]);
      expect(
        () => x.reshaped([3, 3]),
        throwsA(isA<MlxException>()
            .having((e) => e.message, 'message', contains('reshape'))),
      );
      x.dispose();
    });
  });

  group('ops not covered by goldens (hand-verified)', () {
    test('ordering: sorted / argSort / min / prod / argMin', () {
      final a = _f32([3, 1, 2]);
      final s = sorted(a);
      final asrt = argSort(a);
      final m = min(_f32([1, 5, 3, 2], [2, 2]), axes: [1]);
      final p = prod(_f32([1, 2, 3, 4]));
      final am = argMin(a, axis: 0);
      expect(_read(s), [1, 2, 3]);
      expect(_read(asrt), [1, 2, 0]);
      expect(_read(m), [1, 2]);
      expect(_read(p), [24]);
      expect(_read(am), [1]);
      for (final x in [a, s, asrt, m, p, am]) {
        x.dispose();
      }
    });

    test('rounding: floor / ceil / round', () {
      final a = _f32([1.7, -1.2, 1.4, 1.6]);
      final fl = floor(a);
      final ce = ceil(a);
      final ro = round(a);
      expect(_read(fl), [1, -2, 1, 1]);
      expect(_read(ce), [2, -1, 2, 2]);
      expect(_read(ro), [2, -1, 1, 2]);
      for (final x in [a, fl, ce, ro]) {
        x.dispose();
      }
    });

    test('binary: power / subtract / divide / negative', () {
      final a = _f32([2, 3]);
      final b = _f32([3, 2]);
      final pw = power(a, b);
      final su = subtract(_f32([5, 7]), _f32([2, 3]));
      final di = divide(_f32([6, 8]), _f32([2, 4]));
      final ng = negative(_f32([1, -2]));
      expect(_read(pw), [8, 9]);
      expect(_read(su), [3, 4]);
      expect(_read(di), [3, 2]);
      expect(_read(ng), [-1, 2]);
      for (final x in [a, b, pw, su, di, ng]) {
        x.dispose();
      }
    });

    test('logicals: logicalAnd / logicalOr / logicalNot', () {
      final a = _f32([-1, 1, 2, 5]);
      final c1 = a.greater(0); // F T T T
      final c2 = a.less(3); // T T T F
      final and = c1.logicalAnd(c2);
      final or = c1.logicalOr(c2);
      final not = c1.logicalNot();
      expect(_read(and), [0, 1, 1, 0]);
      expect(_read(or), [1, 1, 1, 1]);
      expect(_read(not), [1, 0, 0, 0]);
      for (final x in [a, c1, c2, and, or, not]) {
        x.dispose();
      }
    });

    test('minimum / rsqrt', () {
      final mn = minimum(_f32([1, 5, 3]), _f32([4, 2, 3]));
      final rs = rsqrt(_f32([1, 4, 0.25]));
      expect(_read(mn), [1, 2, 3]);
      final got = _read(rs);
      expect(got[0], closeTo(1.0, 1e-5)); // 1/sqrt(1)
      expect(got[1], closeTo(0.5, 1e-5)); // 1/sqrt(4)
      expect(got[2], closeTo(2.0, 1e-5)); // 1/sqrt(0.25)
      mn.dispose();
      rs.dispose();
    });

    test('logSumExp over all elements', () {
      final a = _f32([0, 0]);
      final r = logSumExp(a);
      expect(r.item(), closeTo(0.6931471, 1e-5)); // ln(2)
      a.dispose();
      r.dispose();
    });
  });

  group('dispose-safety', () {
    test('using an op result after dispose throws StateError', () {
      final a = _f32([1, 2, 3]);
      final r = add(a, a);
      r.dispose();
      expect(() => r.toFloat32List(), throwsStateError);
      expect(() => square(r), throwsStateError);
      a.dispose();
    });
  });
}
