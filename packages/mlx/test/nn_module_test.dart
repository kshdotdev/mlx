// Unit tests for the Module base (no goldens): dotted-path parameter naming
// with nested + list children, strict/non-strict update semantics, the
// combined missing/unexpected error, shape-mismatch reporting, and
// optional-parameter (bias) registration. These pin the checkpoint-naming
// contract that Phase 5 relies on.
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

/// A leaf module with a `weight` and an optional `bias` (registered only when
/// present, so update() strictness stays exact).
class _Leaf extends Module {
  _Leaf(List<int> wShape, {bool bias = true}) {
    param('weight', zeros(wShape));
    if (bias) param('bias', zeros(<int>[wShape.first]));
  }
}

/// A composite: one named child then a list child (keys `items.0`, `items.1`).
class _Net extends Module {
  _Net() {
    a = child('a', _Leaf(<int>[2, 3]));
    items = children('items', <_Leaf>[
      _Leaf(<int>[4, 5]),
      _Leaf(<int>[6, 7], bias: false), // no bias -> only items.1.weight
    ]);
  }

  late final _Leaf a;
  late final List<_Leaf> items;
}

MlxArray _z(List<int> shape) => zeros(shape);

void main() {
  group('parameters() dotted-path naming', () {
    test('nested + list children, exact keys in insertion order', () {
      final net = _Net();
      final params = net.parameters();
      expect(
        params.keys.toList(),
        equals(<String>[
          'a.weight',
          'a.bias',
          'items.0.weight',
          'items.0.bias',
          'items.1.weight',
        ]),
      );
      // Shapes preserved through registration.
      expect(params['a.weight']!.shape, equals(<int>[2, 3]));
      expect(params['items.1.weight']!.shape, equals(<int>[6, 7]));
    });

    test('prefix is threaded through', () {
      final net = _Net();
      final params = net.parameters('model');
      expect(params.keys.first, 'model.a.weight');
      expect(params.containsKey('model.items.1.weight'), isTrue);
    });

    test('optional bias is not registered when absent', () {
      final withBias = _Leaf(<int>[3, 4]);
      final noBias = _Leaf(<int>[3, 4], bias: false);
      expect(withBias.parameters().keys.toList(), equals(<String>['weight', 'bias']));
      expect(noBias.parameters().keys.toList(), equals(<String>['weight']));
    });
  });

  group('update()', () {
    test('strict: assigns every leaf by dotted path', () {
      final net = _Net();
      final flat = <String, MlxArray>{
        for (final e in net.parameters().entries) e.key: ones(e.value.shape),
      };
      net.update(flat);
      // paramOf on the owning leaf returns the new value.
      expect(net.a.paramOf('weight')!.toFloat32List().first, 1.0);
      expect(net.items[1].paramOf('weight')!.toFloat32List().first, 1.0);
    });

    test('strict: lists BOTH missing and unexpected keys in one error', () {
      final net = _Net();
      final flat = <String, MlxArray>{
        'a.weight': _z(<int>[2, 3]),
        // a.bias, items.0.weight, items.0.bias, items.1.weight all MISSING
        'items.9.weight': _z(<int>[1]), // UNEXPECTED
        'bogus': _z(<int>[1]), // UNEXPECTED
      };
      expect(
        () => net.update(flat),
        throwsA(
          isA<ArgumentError>().having((e) => e.message, 'message', allOf(
            contains('missing'),
            contains('a.bias'),
            contains('items.0.weight'),
            contains('items.1.weight'),
            contains('unexpected'),
            contains('items.9.weight'),
            contains('bogus'),
          )),
        ),
      );
    });

    test('non-strict: ignores unexpected but still errors on missing', () {
      final net = _Net();
      final flat = <String, MlxArray>{
        for (final e in net.parameters().entries) e.key: ones(e.value.shape),
        'extra.unused': _z(<int>[1]), // unexpected -> ignored when strict:false
      };
      // With every registered key present, non-strict succeeds despite extra.
      net.update(flat, strict: false);
      expect(net.a.paramOf('bias')!.toFloat32List().first, 1.0);

      // Drop a required key -> non-strict still errors on the missing one.
      final net2 = _Net();
      final missing = <String, MlxArray>{
        for (final e in net2.parameters().entries)
          if (e.key != 'a.bias') e.key: ones(e.value.shape),
      };
      expect(
        () => net2.update(missing, strict: false),
        throwsA(isA<ArgumentError>()
            .having((e) => e.message, 'message', contains('a.bias'))),
      );
    });

    test('shape mismatch names the key, expected, and got', () {
      final net = _Net();
      final flat = <String, MlxArray>{
        for (final e in net.parameters().entries) e.key: ones(e.value.shape),
      };
      flat['a.weight'] = _z(<int>[3, 2]); // was [2, 3]
      expect(
        () => net.update(flat),
        throwsA(isA<ArgumentError>().having((e) => e.message, 'message', allOf(
          contains('a.weight'),
          contains('[2, 3]'),
          contains('[3, 2]'),
        ))),
      );
    });
  });
}
