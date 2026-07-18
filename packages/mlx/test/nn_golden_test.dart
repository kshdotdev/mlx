// L2 golden tests: every nn layer is checked against python mlx.nn (see
// tools/oracle/gen_layer_goldens.py). Goldens are committed; this suite never
// invokes Python. Each case saves the layer parameters under their python
// mlx.nn names; the test loads them via Module.update and compares the forward
// pass. Params and tolerances come from each case's meta.json.
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

GoldenCase _load(String name) => GoldenCase.load(name, subdir: 'layers');

/// Loads the named [keys] from [c] into [m] via Module.update (strict).
void _weights(Module m, GoldenCase c, List<String> keys) =>
    m.update(<String, MlxArray>{for (final k in keys) k: c.named(k)});

/// Runs a single-input/single-output layer golden. [run] builds the layer,
/// loads its weights, and returns the forward pass.
void _single(String name, MlxArray Function(GoldenCase c) run) {
  test(name, () {
    final c = _load(name);
    final out = run(c);
    expectAllClose(out, c.output(0), atol: c.atol, rtol: c.rtol);
    out.dispose();
    c.dispose();
  });
}

void main() {
  group('Linear', () {
    for (final variant in const ['bias', 'nobias']) {
      _single('linear_$variant', (c) {
        final lin = Linear(c.intParam('in_dims'), c.intParam('out_dims'),
            bias: c.boolParam('bias'));
        _weights(lin, c, c.boolParam('bias') ? ['weight', 'bias'] : ['weight']);
        return lin(c.input(0));
      });
    }
  });

  group('Conv1d', () {
    for (final name in const [
      'conv1d_basic',
      'conv1d_strided',
      'conv1d_depthwise',
      'conv1d_pointwise',
      'conv1d_dilation',
    ]) {
      _single(name, (c) {
        final conv = Conv1d(
          c.intParam('in_channels'),
          c.intParam('out_channels'),
          c.intParam('kernel_size'),
          stride: c.intParam('stride'),
          padding: c.intParam('padding'),
          dilation: c.intParam('dilation'),
          groups: c.intParam('groups'),
        );
        _weights(conv, c, ['weight', 'bias']);
        return conv(c.input(0));
      });
    }
  });

  group('Conv2d', () {
    for (final name in const ['conv2d_subsample', 'conv2d_depthwise']) {
      _single(name, (c) {
        final conv = Conv2d(
          c.intParam('in_channels'),
          c.intParam('out_channels'),
          c.intParam('kernel_size'),
          stride: c.intParam('stride'),
          padding: c.intParam('padding'),
          groups: c.intParam('groups'),
        );
        _weights(conv, c, ['weight', 'bias']);
        return conv(c.input(0));
      });
    }
  });

  group('LayerNorm', () {
    for (final variant in const ['bias', 'nobias']) {
      _single('layernorm_$variant', (c) {
        final ln = LayerNorm(c.intParam('dims'),
            eps: c.doubleParam('eps'), bias: c.boolParam('bias'));
        _weights(ln, c, c.boolParam('bias') ? ['weight', 'bias'] : ['weight']);
        return ln(c.input(0));
      });
    }
  });

  group('BatchNorm', () {
    _single('batchnorm_infer', (c) {
      final bn = BatchNorm(c.intParam('num_features'), eps: c.doubleParam('eps'));
      _weights(bn, c, ['weight', 'bias', 'running_mean', 'running_var']);
      return bn(c.input(0));
    });
  });

  group('Embedding', () {
    _single('embedding_lookup', (c) {
      final emb = Embedding(c.intParam('num_embeddings'), c.intParam('dims'));
      _weights(emb, c, ['weight']);
      return emb(c.input(0));
    });
  });

  group('activations', () {
    _single('relu', (c) => relu(c.input(0)));
    _single('silu', (c) => silu(c.input(0)));
    _single('gelu', (c) => gelu(c.input(0)));
  });

  group('LSTM', () {
    test('lstm_seq: sequence + final state', () {
      final c = _load('lstm_seq');
      final lstm = LSTM(c.intParam('input_dims'), c.intParam('hidden_dims'),
          bias: c.boolParam('bias'));
      _weights(lstm, c, ['Wx', 'Wh', 'bias']);

      final x = c.input(0);
      final (seq, (hN, cN)) = lstm(x);
      expectAllClose(seq, c.output(0), atol: c.atol, rtol: c.rtol);
      expectAllClose(hN, c.named('out_h'), atol: c.atol, rtol: c.rtol);
      expectAllClose(cN, c.named('out_c'), atol: c.atol, rtol: c.rtol);
      seq.dispose();
      hN.dispose();
      cN.dispose();
      c.dispose();
    });

    // Pure Dart-side check: step()-loop == sequence call.
    test('lstm_seq: step()-loop equivalence', () {
      final c = _load('lstm_seq');
      expect(c.boolParam('step_check'), isTrue);
      final lstm = LSTM(c.intParam('input_dims'), c.intParam('hidden_dims'),
          bias: c.boolParam('bias'));
      _weights(lstm, c, ['Wx', 'Wh', 'bias']);

      final x = c.input(0); // [B, T, D]
      final b = x.shape[0];
      final t = x.shape[1];
      final h = c.intParam('hidden_dims');
      final (seq, _) = lstm(x);

      var hState = zeros([b, h]);
      var cState = zeros([b, h]);
      for (var i = 0; i < t; i++) {
        final sliced = x.sliceAxis(1, begin: i, end: i + 1);
        final xt = sliced.squeezed([1]);
        final (hNew, cNew) = lstm.step(xt, hState, cState);
        final seqSlice = seq.sliceAxis(1, begin: i, end: i + 1);
        final expected = seqSlice.squeezed([1]);
        expectAllClose(hNew, expected, atol: c.atol, rtol: c.rtol);
        sliced.dispose();
        xt.dispose();
        seqSlice.dispose();
        expected.dispose();
        hState = hNew;
        cState = cNew;
      }
      seq.dispose();
      c.dispose();
    });
  });

  group('weight loading (integration)', () {
    test('model_tiny: load safetensors -> update strict -> forward', () {
      final c = _load('model_tiny');
      final keys = c.stringList('checkpoint_keys');
      // Build the flat checkpoint from the loaded tensors (python-mlx names).
      final flat = <String, MlxArray>{for (final k in keys) k: c.named(k)};

      final net = _Net(8, 16);
      net.update(flat); // strict: names must match 1:1
      final y = net(c.input(0));
      expectAllClose(y, c.output(0), atol: c.atol, rtol: c.rtol);
      y.dispose();
      c.dispose();
    });
  });
}

/// Dart mirror of the generator's `Block` (nested Linear, optional-bias lin2).
class _Block extends Module {
  _Block(int d, int h) {
    lin1 = child('lin1', Linear(d, h));
    lin2 = child('lin2', Linear(h, d, bias: false));
  }

  late final Linear lin1;
  late final Linear lin2;

  MlxArray call(MlxArray x) {
    final a = lin1(x);
    final r = relu(a);
    final y = lin2(r);
    a.dispose();
    r.dispose();
    return y;
  }
}

/// Dart mirror of the generator's `Net` (LayerNorm + list of Blocks).
class _Net extends Module {
  _Net(int d, int h) {
    norm = child('norm', LayerNorm(d));
    blocks = children('blocks', <_Block>[_Block(d, h), _Block(d, h)]);
  }

  late final LayerNorm norm;
  late final List<_Block> blocks;

  MlxArray call(MlxArray x) {
    var h = norm(x);
    for (final b in blocks) {
      final next = b(h);
      h.dispose();
      h = next;
    }
    return h;
  }
}
