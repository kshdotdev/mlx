// Tests for the random ops (random.h): key construction, categorical sampling
// determinism, and a golden vs Python MLX with the same explicit key
// (mx.random.key(42)). See tools/oracle/gen_op_goldens.py (categorical_key).
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

List<int> _ints(MlxArray a) {
  final i = a.astype(DType.int32);
  try {
    return i.toInt32List().toList();
  } finally {
    i.dispose();
  }
}

void main() {
  group('randomKey', () {
    test('same seed -> identical key', () {
      final k1 = randomKey(7);
      final k2 = randomKey(7);
      expect(_ints(k1), equals(_ints(k2)));
      k1.dispose();
      k2.dispose();
    });

    test('key(42) matches Python MLX ([0, 42])', () {
      final k = randomKey(42);
      expect(_ints(k), equals(<int>[0, 42]));
      k.dispose();
    });
  });

  group('categorical determinism', () {
    // A batch of distinct logit rows so different keys are overwhelmingly
    // likely to change at least one sampled index.
    MlxArray logits() => MlxArray.fromList(<double>[
          for (var r = 0; r < 32; r++)
            for (var c = 0; c < 8; c++) (r * 0.13 + c * 0.31) % 2.0 - 1.0,
        ], <int>[32, 8]);

    test('same key twice -> identical samples', () {
      final l = logits();
      final key = randomKey(123);
      final a = categorical(l, key: key);
      final b = categorical(l, key: key);
      expect(_ints(a), equals(_ints(b)));
      l.dispose();
      key.dispose();
      a.dispose();
      b.dispose();
    });

    test('different keys -> different samples (overwhelmingly)', () {
      final l = logits();
      final k1 = randomKey(1);
      final k2 = randomKey(2);
      final a = categorical(l, key: k1);
      final b = categorical(l, key: k2);
      expect(_ints(a), isNot(equals(_ints(b))));
      l.dispose();
      k1.dispose();
      k2.dispose();
      a.dispose();
      b.dispose();
    });

    test('drops the sampled axis: [B, V] -> [B]', () {
      final l = logits();
      final key = randomKey(5);
      final s = categorical(l, key: key);
      expect(s.shape, equals(<int>[32]));
      l.dispose();
      key.dispose();
      s.dispose();
    });
  });

  group('categorical golden (explicit key, vs Python MLX)', () {
    test('categorical_key', () {
      final c = GoldenCase.load('categorical_key');
      // Reconstruct the exact key from the recorded seed to prove mlx-c key
      // derivation matches Python's (the golden also stores in_key).
      final key = randomKey(42);
      expect(_ints(key), equals(_ints(c.named('in_key'))));
      final out = categorical(c.input(0), key: key);
      expect(_ints(out), equals(_ints(c.output(0))));
      key.dispose();
      out.dispose();
      c.dispose();
    });
  });
}
