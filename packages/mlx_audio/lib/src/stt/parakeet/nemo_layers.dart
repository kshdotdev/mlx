/// Parakeet RNN-T decoder side: prediction network + joint network.
///
/// Dart port of `NemoRNNTLayers.swift`. Structure and op order follow the Swift
/// 1:1; the numerics match parakeet-mlx `rnnt.{PredictNetwork,JointNetwork}` (the
/// reference both ports share), so the module goldens generated from parakeet-mlx
/// pass here.
///
/// Registered names equal the checkpoint keys (post-remap): the stacked LSTM
/// registers its layers under `lstm` (→ `lstm.0`, `lstm.1`, ... exactly as the
/// NeMo checkpoint stores them), the prediction wrapper under `prediction`
/// (→ `prediction.embed`, `prediction.dec_rnn`), and the joint output linear
/// under `joint_net` (the checkpoint's `joint.joint_net.2.*` collapses to
/// `joint.joint_net.*` via `ParakeetTdtModel.remapKey`).
///
/// The predict step follows the Swift `predictBatched`: a blank token's embedding
/// is masked to zero (blank_as_pad), so the decode loop can feed the blank id
/// directly. Batched B>1 prediction is a Phase-6 concern; this port and the
/// goldens exercise the B=1 serial-decode path.
library;

import 'package:mlx/mlx.dart';

import 'parakeet_config.dart';

/// Stacked (multi-layer) LSTM (`NemoStackedLSTM`). Registers its per-layer
/// [LSTM]s under `lstm` (keys `lstm.0`, `lstm.1`, ...). Input is `[B, T, D]`;
/// [call] returns the top-layer hidden sequence `[B, T, H]` and the stacked
/// final state `(hidden [L, B, H], cell [L, B, H])`.
class StackedLstm extends Module {
  StackedLstm({
    required int inputSize,
    required this.hiddenSize,
    this.numLayers = 1,
    bool bias = true,
  }) {
    _layers = children('lstm', <LSTM>[
      for (var i = 0; i < numLayers; i++)
        LSTM(i == 0 ? inputSize : hiddenSize, hiddenSize, bias: bias),
    ]);
  }

  final int numLayers;
  final int hiddenSize;
  late final List<LSTM> _layers;

  /// Runs the stack over [x] `[B, T, D]`. [hidden]/[cell] are the stacked
  /// per-layer state `[L, B, H]` (default: zeros). Returns
  /// `(output [B, T, H], (hidden [L, B, H], cell [L, B, H]))`.
  (MlxArray, (MlxArray, MlxArray)) call(
    MlxArray x, {
    MlxArray? hidden,
    MlxArray? cell,
  }) {
    final perHidden = _splitState(hidden);
    final perCell = _splitState(cell);

    var output = x;
    var ownsOutput = false;
    final nextHidden = <MlxArray>[];
    final nextCell = <MlxArray>[];

    for (var i = 0; i < numLayers; i++) {
      final (seq, (hLast, cLast)) =
          _layers[i](output, hidden: perHidden[i], cell: perCell[i]);
      if (ownsOutput) output.dispose();
      output = seq;
      ownsOutput = true;
      nextHidden.add(hLast);
      nextCell.add(cLast);
    }

    final hStack = stacked(nextHidden, axis: 0);
    final cStack = stacked(nextCell, axis: 0);
    for (final a in nextHidden) {
      a.dispose();
    }
    for (final a in nextCell) {
      a.dispose();
    }
    for (final a in perHidden) {
      a?.dispose();
    }
    for (final a in perCell) {
      a?.dispose();
    }
    return (output, (hStack, cStack));
  }

  /// Splits a stacked state `[L, B, H]` into `numLayers` per-layer `[B, H]`
  /// slices (or a list of nulls when [state] is null).
  List<MlxArray?> _splitState(MlxArray? state) {
    if (state == null) {
      return List<MlxArray?>.filled(numLayers, null);
    }
    final parts = split(state, numLayers, axis: 0);
    final out = <MlxArray?>[];
    for (final p in parts) {
      out.add(p.squeezed(<int>[0]));
      p.dispose();
    }
    return out;
  }
}

/// The RNN-T prediction sub-tree (`NemoRNNTPrediction`): token [Embedding] +
/// [StackedLstm]. Registered under `embed` / `dec_rnn`.
class RnntPrediction extends Module {
  RnntPrediction(
    PredictConfig args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  }) {
    final embeddingCount =
        args.blankAsPad ? args.vocabSize + 1 : args.vocabSize;
    child('embed',
        quant.makeEmbedding('$path.embed', embeddingCount, args.prednet.predHidden));
    child(
      'dec_rnn',
      StackedLstm(
        inputSize: args.prednet.predHidden,
        hiddenSize: args.prednet.rnnHiddenSize ?? args.prednet.predHidden,
        numLayers: args.prednet.predRnnLayers,
      ),
    );
  }

  EmbeddingLike get embed => childOf('embed')! as EmbeddingLike;
  StackedLstm get decRnn => childOf('dec_rnn')! as StackedLstm;
}

/// The prediction network (`NemoPredictNetwork`). Registered under `prediction`.
///
/// [step] runs one decode step over `[B, 1]` token ids, masking the blank
/// token's embedding to zero (mirrors the Swift `predictBatched`). [zeroState]
/// produces the zeroed initial `(hidden, cell)` for a batch.
class PredictNetwork extends Module {
  PredictNetwork(
    PredictConfig args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = 'decoder',
  })  : predHidden = args.prednet.predHidden,
        numLayers = args.prednet.predRnnLayers,
        hiddenSize = args.prednet.rnnHiddenSize ?? args.prednet.predHidden {
    child('prediction',
        RnntPrediction(args, quant: quant, path: '$path.prediction'));
  }

  final int predHidden;
  final int numLayers;
  final int hiddenSize;

  RnntPrediction get prediction => childOf('prediction')! as RnntPrediction;

  /// Zeroed initial state `(hidden [L, B, H], cell [L, B, H])`.
  (MlxArray, MlxArray) zeroState(int batch) => (
        zeros(<int>[numLayers, batch, hiddenSize]),
        zeros(<int>[numLayers, batch, hiddenSize]),
      );

  /// One decode step over [tokenIds] `[B, 1]` (int32) with prior state
  /// [hidden]/[cell] `[L, B, H]`. Returns `(pred [B, 1, H], (hidden, cell))`.
  /// A token equal to [blankId] contributes a zero embedding (blank_as_pad).
  (MlxArray, (MlxArray, MlxArray)) step(
    MlxArray tokenIds,
    MlxArray hidden,
    MlxArray cell, {
    required int blankId,
  }) {
    final batch = tokenIds.shape[0];

    // Safe ids: map the blank token to row 0 so the gather stays in range even
    // when blank_as_pad is false (its embedding is masked out below regardless).
    final blankMask2d = tokenIds.equal(blankId);
    final zeroId = MlxArray.scalar(0, DType.int32);
    final safeIds = which(blankMask2d, zeroId, tokenIds);
    zeroId.dispose();
    blankMask2d.dispose();

    final embedded = prediction.embed(safeIds).reshaped(
        <int>[batch, 1, predHidden]);
    safeIds.dispose();

    final blankMask = tokenIds.reshaped(<int>[batch, 1, 1]).equal(blankId);
    final zeroEmbed = MlxArray.scalar(0);
    final masked = which(blankMask, zeroEmbed, embedded);
    zeroEmbed.dispose();
    blankMask.dispose();
    embedded.dispose();

    final result = prediction.decRnn(masked, hidden: hidden, cell: cell);
    masked.dispose();
    return result;
  }
}

/// The joint network (`NemoJointNetwork`): `joint_net(act(enc(e) + pred(p)))`.
///
/// Registered under `pred` / `enc` / `joint_net`. Output classes number
/// `numClasses + 1 + numExtraOutputs` (vocab + blank + TDT durations).
class JointNetwork extends Module {
  JointNetwork(
    JointConfig args, {
    QuantizationContext quant = QuantizationContext.none,
    String path = 'joint',
  })  : numClasses = args.numClasses + 1 + args.numExtraOutputs,
        _activation = args.jointnet.activation.toLowerCase() {
    child('pred',
        quant.makeLinear('$path.pred', args.jointnet.predHidden, args.jointnet.jointHidden));
    child('enc',
        quant.makeLinear('$path.enc', args.jointnet.encoderHidden, args.jointnet.jointHidden));
    child('joint_net',
        quant.makeLinear('$path.joint_net', args.jointnet.jointHidden, numClasses));
  }

  final int numClasses;
  final String _activation;

  LinearLike get _pred => childOf('pred')! as LinearLike;
  LinearLike get _enc => childOf('enc')! as LinearLike;
  LinearLike get _jointNet => childOf('joint_net')! as LinearLike;

  /// Joint logits for encoder output [encOut] `[B, T, D_enc]` and prediction
  /// [predOut] `[B, U, D_pred]`. Returns `[B, T, U, numClasses]`.
  MlxArray call(MlxArray encOut, MlxArray predOut) {
    final encP = _enc(encOut);
    final predP = _pred(predOut);
    final encE = encP.expandedDimensions(2);
    encP.dispose();
    final predE = predP.expandedDimensions(1);
    predP.dispose();
    final sum = add(encE, predE);
    encE.dispose();
    predE.dispose();
    final activated = _activate(sum);
    sum.dispose();
    final out = _jointNet(activated);
    activated.dispose();
    return out;
  }

  MlxArray _activate(MlxArray x) {
    switch (_activation) {
      case 'relu':
        return relu(x);
      case 'sigmoid':
        return sigmoid(x);
      default:
        return tanh(x);
    }
  }
}
