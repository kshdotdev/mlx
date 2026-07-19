// Unit + integration tests for the structural quantization machinery:
//   * Module.leafModules() / replaceModule() (incl. list-child index paths)
//   * Quantization / PerLayerQuantization config parsing (Swift-port semantics)
//   * quantizeModel(): .scales-gated swaps, non-Linear untouched, subtree skip,
//     then strict update() with python packed keys binds + forwards (goldens),
//     and the negative missing-.scales case.
//   * validateQuantizedWeights(): companion-key / packed / shape invariants.
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

// --- tiny trees for leafModules / replaceModule -----------------------------
class _Leaf extends Module {
  _Leaf([List<int> shape = const <int>[2, 2]]) {
    param('weight', zeros(shape));
  }
}

class _Mid extends Module {
  _Mid() {
    child('a', _Leaf());
    children('list', <_Leaf>[_Leaf(), _Leaf()]);
  }
}

class _Root extends Module {
  _Root() {
    child('mid', _Mid());
    child('solo', _Leaf());
  }
}

// --- dynamically-dispatching model (so a registry swap is visible in call) --
MlxArray _apply(Module m, MlxArray x) {
  if (m is QuantizedLinear) return m(x);
  if (m is Linear) return m(x);
  if (m is LayerNorm) return m(x);
  throw StateError('unhandled module ${m.runtimeType}');
}

class _Block extends Module {
  _Block() {
    child('lin1', Linear(32, 64));
    child('lin2', Linear(64, 32, bias: false));
  }

  MlxArray call(MlxArray x) {
    final a = _apply(childOf('lin1')!, x);
    final r = relu(a);
    a.dispose();
    final y = _apply(childOf('lin2')!, r);
    r.dispose();
    return y;
  }
}

class _Net extends Module {
  _Net() {
    child('norm', LayerNorm(32));
    children('blocks', <_Block>[_Block(), _Block()]);
  }

  MlxArray call(MlxArray x) {
    var h = _apply(childOf('norm')!, x);
    for (final key in const ['blocks.0', 'blocks.1']) {
      final blk = childOf(key)! as _Block;
      final next = blk(h);
      h.dispose();
      h = next;
    }
    return h;
  }
}

void main() {
  group('leafModules()', () {
    test('flattens to dotted leaf paths (incl. list-child indices)', () {
      final root = _Root();
      final leaves = root.leafModules();
      expect(
        leaves.keys.toSet(),
        equals(<String>{'mid.a', 'mid.list.0', 'mid.list.1', 'solo'}),
      );
      // Every returned module is a leaf (no child modules of its own).
      for (final m in leaves.values) {
        expect(m.leafModules(), isEmpty);
      }
      // Paths line up with parameters() keys.
      expect(root.parameters().keys, contains('mid.list.1.weight'));
    });

    test('a module with no child modules exposes no leaves (it is the leaf)',
        () {
      expect(_Leaf().leafModules(), isEmpty);
    });
  });

  group('replaceModule()', () {
    test('swaps a named child', () {
      final root = _Root();
      final fresh = _Leaf(<int>[5, 5]);
      root.replaceModule('solo', fresh);
      expect(identical(root.childOf('solo'), fresh), isTrue);
      expect(root.parameters()['solo.weight']!.shape, equals(<int>[5, 5]));
    });

    test('swaps a list-child element by index path', () {
      final root = _Root();
      final fresh = _Leaf(<int>[7, 7]);
      root.replaceModule('mid.list.0', fresh);
      expect(root.parameters()['mid.list.0.weight']!.shape, equals(<int>[7, 7]));
      // sibling untouched
      expect(root.parameters()['mid.list.1.weight']!.shape, equals(<int>[2, 2]));
    });

    test('swaps a whole subtree module', () {
      final root = _Root();
      final fresh = _Leaf(<int>[3, 3]);
      root.replaceModule('mid', fresh);
      expect(root.parameters().containsKey('mid.weight'), isTrue);
      expect(root.parameters().containsKey('mid.a.weight'), isFalse);
    });

    test('throws on an unknown path', () {
      final root = _Root();
      expect(() => root.replaceModule('nope', _Leaf()),
          throwsA(isA<ArgumentError>()));
      expect(() => root.replaceModule('mid.a.weight', _Leaf()),
          throwsA(isA<ArgumentError>()));
    });
  });

  group('Quantization / PerLayerQuantization parsing', () {
    test('Quantization.fromJson reads group_size/bits, defaults mode affine',
        () {
      final q = Quantization.fromJson(<String, Object?>{
        'group_size': 32,
        'bits': 8,
      });
      expect(q.groupSize, 32);
      expect(q.bits, 8);
      expect(q.mode, 'affine');
    });

    test('resolveFor: explicit object wins, false skips, else global default',
        () {
      // Mirrors the interleaved config.json shape (Swift QuantizationContainer).
      final plq = PerLayerQuantization.fromJson(<String, Object?>{
        'group_size': 64,
        'bits': 4,
        'mode': 'affine',
        'quant_method': 'mlx', // non-layer key -> ignored
        'model.embed_tokens': <String, Object?>{'group_size': 32, 'bits': 4},
        'model.layers.0.self_attn.q_norm': false, // -> skip
      });
      // global default
      final g = plq.resolveFor('model.layers.5.mlp.gate')!;
      expect(<int>[g.groupSize, g.bits], equals(<int>[64, 4]));
      // explicit per-layer override
      final e = plq.resolveFor('model.embed_tokens')!;
      expect(<int>[e.groupSize, e.bits], equals(<int>[32, 4]));
      // explicit skip
      expect(plq.resolveFor('model.layers.0.self_attn.q_norm'), isNull);
    });
  });

  group('quantizeModel()', () {
    test('swaps Linear leaves whose .scales exists; leaves others untouched',
        () {
      final net = _Net();
      // A checkpoint that quantizes every lin* but NOT norm.
      final scales = <String>{
        'blocks.0.lin1.scales', 'blocks.0.lin2.scales',
        'blocks.1.lin1.scales', 'blocks.1.lin2.scales',
      };
      quantizeModel(net, (path, m) =>
          scales.contains('$path.scales')
              ? const Quantization(groupSize: 32, bits: 4)
              : null);

      // Linear -> QuantizedLinear for the gated leaves.
      expect(net.leafModules()['blocks.0.lin1'], isA<QuantizedLinear>());
      expect(net.leafModules()['blocks.1.lin2'], isA<QuantizedLinear>());
      // norm (a LayerNorm, and ungated) stays put.
      expect(net.leafModules()['norm'], isA<LayerNorm>());
      // Packed placeholder keys now present.
      final keys = net.parameters().keys.toSet();
      expect(keys, containsAll(<String>[
        'blocks.0.lin1.weight',
        'blocks.0.lin1.scales',
        'blocks.0.lin1.biases',
        'blocks.0.lin1.bias',
        'blocks.0.lin2.scales', // lin2 has no bias
      ]));
      expect(keys.contains('blocks.0.lin2.bias'), isFalse);
    });

    test('subtree skip via path prefix keeps that subtree float', () {
      final net = _Net();
      quantizeModel(net, (path, m) {
        if (path.startsWith('blocks.1')) return null; // skip whole subtree
        if (m is Linear) return const Quantization(groupSize: 32, bits: 4);
        return null;
      });
      expect(net.leafModules()['blocks.0.lin1'], isA<QuantizedLinear>());
      expect(net.leafModules()['blocks.1.lin1'], isA<Linear>());
      expect(net.leafModules()['blocks.1.lin1'], isNot(isA<QuantizedLinear>()));
    });

    test('quantizeModel -> strict update(packed) -> forward matches python',
        () {
      final c = GoldenCase.load('quant_model', subdir: 'layers');
      final keys = c.stringList('checkpoint_keys');
      final flat = <String, MlxArray>{for (final k in keys) k: c.named(k)};

      final net = _Net();
      // .scales-presence-gated filter (the loader pattern).
      quantizeModel(net, (path, m) =>
          flat.containsKey('$path.scales')
              ? Quantization(
                  groupSize: c.intParam('group_size'), bits: c.intParam('bits'))
              : null);

      net.update(flat); // strict: packed keys must bind 1:1
      final y = net(c.input(0));
      expectAllClose(y, c.output(0), atol: c.atol, rtol: c.rtol);
      y.dispose();
      c.dispose();
    });

    test('negative: a packed .weight missing its .scales fails strict update',
        () {
      final ql = QuantizedLinear(32, 64, groupSize: 32, bits: 4);
      // Provide weight/bias but omit scales+biases -> strict update reports the
      // missing companion keys.
      final packed = zeros(<int>[64, 4], dtype: DType.uint32);
      final bias = zeros(<int>[64]);
      expect(
        () => ql.update(<String, MlxArray>{'weight': packed, 'bias': bias}),
        throwsA(isA<ArgumentError>().having((e) => e.message, 'message',
            allOf(contains('missing'), contains('scales'), contains('biases')))),
      );
      packed.dispose();
      bias.dispose();
    });
  });

  group('parseQuantization()', () {
    test('compact {group_size, bits} -> global affine default, no per-layer', () {
      final plq = parseQuantization(<String, Object?>{
        'quantization': <String, Object?>{'group_size': 64, 'bits': 4},
      })!;
      final g = plq.resolveFor('any.layer')!;
      expect(<int>[g.groupSize, g.bits], equals(<int>[64, 4]));
      expect(g.mode, 'affine');
    });

    test('accepts the quantization_config alias (Cohere pattern)', () {
      final plq = parseQuantization(<String, Object?>{
        'quantization_config': <String, Object?>{'group_size': 32, 'bits': 8},
      })!;
      expect(plq.resolveFor('x')!.bits, 8);
    });

    test('returns null when no quantization block is present', () {
      expect(parseQuantization(<String, Object?>{'model_type': 'whisper'}),
          isNull);
    });
  });

  group('QuantizationContext', () {
    // A checkpoint that quantized lin1 in both blocks but nothing else.
    Map<String, MlxArray> scalesOnly() => <String, MlxArray>{
          'blocks.0.lin1.scales': zeros(<int>[64, 1]),
          'blocks.1.lin1.scales': zeros(<int>[64, 1]),
        };

    test('fromWeights derives the scales-gated paths', () {
      final w = scalesOnly();
      final ctx = QuantizationContext.fromWeights(w,
          config: const PerLayerQuantization(
              defaultQuantization: Quantization(groupSize: 32, bits: 4)));
      expect(ctx.scalesKeys,
          equals(<String>{'blocks.0.lin1', 'blocks.1.lin1'}));
      expect(ctx.isActive, isTrue);
      for (final v in w.values) {
        v.dispose();
      }
    });

    test('makeLinear quantizes iff gated; else builds a float Linear', () {
      final ctx = QuantizationContext(
        config: const PerLayerQuantization(
            defaultQuantization: Quantization(groupSize: 32, bits: 4)),
        scalesKeys: const <String>{'blocks.0.lin1'},
      );
      // Gated -> QuantizedLinear (and it is also a LinearLike).
      final q = ctx.makeLinear('blocks.0.lin1', 32, 64);
      expect(q, isA<QuantizedLinear>());
      expect(q, isA<LinearLike>());
      // Ungated (no .scales) -> plain Linear.
      final f = ctx.makeLinear('blocks.0.lin2', 32, 64);
      expect(f, isA<Linear>());
      expect(f, isNot(isA<QuantizedLinear>()));
    });

    test('a per-layer false skips even when .scales is present', () {
      final ctx = QuantizationContext(
        config: const PerLayerQuantization(
          defaultQuantization: Quantization(groupSize: 32, bits: 4),
          perLayer: <String, Quantization?>{'blocks.0.lin1': null},
        ),
        scalesKeys: const <String>{'blocks.0.lin1'},
      );
      expect(ctx.resolve('blocks.0.lin1'), isNull);
      expect(ctx.makeLinear('blocks.0.lin1', 32, 64), isA<Linear>());
    });

    test('the none context builds everything float', () {
      const ctx = QuantizationContext.none;
      expect(ctx.isActive, isFalse);
      expect(ctx.makeLinear('anything', 32, 64), isA<Linear>());
      expect(ctx.makeEmbedding('anything', 8, 16), isA<Embedding>());
    });

    test('makeEmbedding quantizes a gated table via asLinear-capable kind', () {
      final ctx = QuantizationContext(
        config: const PerLayerQuantization(
            defaultQuantization: Quantization(groupSize: 64, bits: 4)),
        scalesKeys: const <String>{'decoder.embed_tokens'},
      );
      final e = ctx.makeEmbedding('decoder.embed_tokens', 100, 64);
      expect(e, isA<QuantizedEmbedding>());
      expect(e, isA<EmbeddingLike>());
    });
  });

  group('validateQuantizedWeights()', () {
    MlxArray f(List<int> s) => zeros(s);
    MlxArray u(List<int> s) => zeros(s, dtype: DType.uint32);

    test('accepts a well-formed quantized checkpoint', () {
      final w = <String, MlxArray>{
        'l.weight': u(<int>[64, 4]),
        'l.scales': f(<int>[64, 1]),
        'l.biases': f(<int>[64, 1]),
        'other.weight': f(<int>[8, 8]), // plain float weight, no scales needed
      };
      expect(() => validateQuantizedWeights(w), returnsNormally);
    });

    test('rejects a packed weight with no .scales companion', () {
      final w = <String, MlxArray>{'l.weight': u(<int>[64, 4])};
      expect(() => validateQuantizedWeights(w),
          throwsA(isA<ArgumentError>().having(
              (e) => e.message, 'message', contains('l.scales'))));
    });

    test('rejects a .scales with no .weight companion', () {
      final w = <String, MlxArray>{'l.scales': f(<int>[64, 1])};
      expect(() => validateQuantizedWeights(w),
          throwsA(isA<ArgumentError>().having(
              (e) => e.message, 'message', contains('l.weight'))));
    });

    test('rejects biases whose shape differs from scales', () {
      final w = <String, MlxArray>{
        'l.weight': u(<int>[64, 4]),
        'l.scales': f(<int>[64, 1]),
        'l.biases': f(<int>[64, 2]), // mismatch
      };
      expect(() => validateQuantizedWeights(w),
          throwsA(isA<ArgumentError>().having(
              (e) => e.message, 'message', contains('shape'))));
    });
  });
}
