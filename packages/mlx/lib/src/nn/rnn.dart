import '../core/array.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import '../ops/ops.dart';
import 'module.dart';

/// A single-layer LSTM (python `mlx.nn.LSTM`).
///
/// Parameters (verified against python `mlx.nn.LSTM` source): `Wx` `[4H, D]`,
/// `Wh` `[4H, H]`, and optional `bias` `[4H]`. The stacked gate projection is
/// split into `i, f, g, o` (input, forget, cell, output) in that order, then:
///
/// ```
/// i = sigmoid(i); f = sigmoid(f); g = tanh(g); o = sigmoid(o)
/// c' = f * c + i * g
/// h' = o * tanh(c')
/// ```
///
/// The input is `[B, T, D]` (or `[T, D]`); [call] returns the hidden sequence
/// `[B, T, H]` and the final `(h, c)`. [step] runs one timestep for decode
/// loops. The zero-state default matches the reference (a zero initial hidden
/// contributes nothing through `h @ Wh.T`, and a zero initial cell drops the
/// `f * c` term).
class LSTM extends Module {
  LSTM(int inputDims, int hiddenDims, {bool bias = true})
      : _hiddenDims = hiddenDims {
    param('Wx', zeros(<int>[4 * hiddenDims, inputDims]));
    param('Wh', zeros(<int>[4 * hiddenDims, hiddenDims]));
    if (bias) param('bias', zeros(<int>[4 * hiddenDims]));
  }

  final int _hiddenDims;

  /// One LSTM timestep: given input `xt` `[.., D]` and previous state `h`/`c`
  /// `[.., H]`, returns the next `(h', c')`.
  (MlxArray, MlxArray) step(MlxArray xt, MlxArray h, MlxArray c) {
    final wxT = paramOf('Wx')!.transposed();
    var ifgo = matmul(xt, wxT); // [.., 4H]
    wxT.dispose();
    final whT = paramOf('Wh')!.transposed();
    final hProj = matmul(h, whT);
    whT.dispose();
    final summed = add(ifgo, hProj);
    ifgo.dispose();
    hProj.dispose();
    ifgo = summed;
    final bias = paramOf('bias');
    if (bias != null) {
      final biased = add(ifgo, bias);
      ifgo.dispose();
      ifgo = biased;
    }

    final gates = split(ifgo, 4, axis: -1); // i, f, g, o
    ifgo.dispose();
    final i = sigmoid(gates[0]);
    final f = sigmoid(gates[1]);
    final g = tanh(gates[2]);
    final o = sigmoid(gates[3]);
    for (final gate in gates) {
      gate.dispose();
    }

    final fc = multiply(f, c);
    final ig = multiply(i, g);
    final cNew = add(fc, ig);
    fc.dispose();
    ig.dispose();
    final tanhC = tanh(cNew);
    final hNew = multiply(o, tanhC);
    tanhC.dispose();
    i.dispose();
    f.dispose();
    g.dispose();
    o.dispose();
    return (hNew, cNew);
  }

  /// Runs the whole sequence, returning `(hiddenSeq, (hLast, cLast))`.
  ///
  /// [x] is `[B, T, D]` or `[T, D]`; `hiddenSeq` is `[B, T, H]` / `[T, H]`.
  /// Optional [hidden]/[cell] seed the recurrence (default: zeros).
  (MlxArray, (MlxArray, MlxArray)) call(
    MlxArray x, {
    MlxArray? hidden,
    MlxArray? cell,
  }) {
    final timeAxis = x.ndim - 2;
    final seqLen = x.shape[timeAxis];
    final stateShape = _stateShape(x);
    var h = hidden ?? zeros(stateShape);
    var c = cell ?? zeros(stateShape);

    final allHidden = <MlxArray>[];
    for (var t = 0; t < seqLen; t++) {
      final sliced = x.sliceAxis(timeAxis, begin: t, end: t + 1);
      final xt = sliced.squeezed(<int>[timeAxis]);
      sliced.dispose();
      final (hNew, cNew) = step(xt, h, c);
      xt.dispose();
      allHidden.add(hNew);
      h = hNew;
      c = cNew;
    }

    final hiddenSeq = stacked(allHidden, axis: -2);
    return (hiddenSeq, (h, c));
  }

  /// The `[.., H]` state shape for input [x] (drop the time axis, set the last
  /// axis to the hidden size).
  List<int> _stateShape(MlxArray x) {
    final s = x.shape;
    final timeAxis = x.ndim - 2;
    final lead = <int>[
      for (var i = 0; i < s.length; i++)
        if (i != timeAxis) s[i],
    ];
    lead[lead.length - 1] = _hiddenDims;
    return lead;
  }
}
