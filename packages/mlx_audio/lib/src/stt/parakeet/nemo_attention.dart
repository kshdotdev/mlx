/// NeMo relative-position multi-head attention (Conformer self-attention).
///
/// Dart port of `NemoAttention.swift` — the `rel_pos` attention used by every
/// Parakeet Conformer block, plus its relative-position sinusoidal table. The
/// math mirrors parakeet-mlx `attention.RelPositionMultiHeadAttention` /
/// `RelPositionalEncoding` (the reference the Swift itself followed), so the
/// module goldens generated from parakeet-mlx pass against this port.
///
/// Registered parameter names equal the checkpoint keys: `linear_q`, `linear_k`,
/// `linear_v`, `linear_out`, `linear_pos`, `pos_bias_u`, `pos_bias_v`.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

/// Relative shift used by the NeMo rel-pos attention (NemoAttention.swift:79,
/// parakeet-mlx `rel_shift`). Left-pads the last axis by one, reshapes so the
/// position axis slides by one per query step, drops the padded row, and
/// restores the shape — turning a `[B, H, Tq, pos_len]` score matrix into the
/// query-relative alignment. A pure rearrangement (no arithmetic).
MlxArray relShift(MlxArray x) {
  final s = x.shape;
  final b = s[0];
  final h = s[1];
  final tq = s[2];
  final posLen = s[3];

  final p = padded(x, low: <int>[0, 0, 0, 1], high: <int>[0, 0, 0, 0]);
  final reshaped = p.reshaped(<int>[b, h, posLen + 1, tq]);
  p.dispose();
  final shifted = reshaped.sliceAxis(2, begin: 1); // drop first row on axis 2
  reshaped.dispose();
  final out = shifted.reshaped(<int>[b, h, tq, posLen]);
  shifted.dispose();
  return out;
}

/// Relative-position multi-head attention (NemoAttention.swift
/// `NemoRelPositionMultiHeadAttention`).
///
/// Scores are `softmax((q+u)·kᵀ · scale + relShift((q+v)·pᵀ) · scale)`, computed
/// by feeding the position term as the additive mask of the fused
/// `scaledDotProductAttention`. B=1 whole-clip attention is unmasked; the
/// optional [mask] is added exactly as the Swift does (`matrixBD + mask`).
class RelPositionMultiHeadAttention extends Module {
  RelPositionMultiHeadAttention(
    this.nHead,
    this.nFeat, {
    bool bias = true,
    QuantizationContext quant = QuantizationContext.none,
    String path = '',
  })  : headDim = nFeat ~/ nHead,
        scale = math.pow(nFeat ~/ nHead, -0.5).toDouble() {
    child('linear_q', quant.makeLinear('$path.linear_q', nFeat, nFeat, bias: bias));
    child('linear_k', quant.makeLinear('$path.linear_k', nFeat, nFeat, bias: bias));
    child('linear_v', quant.makeLinear('$path.linear_v', nFeat, nFeat, bias: bias));
    child('linear_out',
        quant.makeLinear('$path.linear_out', nFeat, nFeat, bias: bias));
    child('linear_pos',
        quant.makeLinear('$path.linear_pos', nFeat, nFeat, bias: false));
    param('pos_bias_u', zeros(<int>[nHead, headDim]));
    param('pos_bias_v', zeros(<int>[nHead, headDim]));
  }

  final int nHead;
  final int nFeat;
  final int headDim;
  final double scale;

  LinearLike get _linearQ => childOf('linear_q')! as LinearLike;
  LinearLike get _linearK => childOf('linear_k')! as LinearLike;
  LinearLike get _linearV => childOf('linear_v')! as LinearLike;
  LinearLike get _linearOut => childOf('linear_out')! as LinearLike;
  LinearLike get _linearPos => childOf('linear_pos')! as LinearLike;

  MlxArray call(
    MlxArray q,
    MlxArray k,
    MlxArray v, {
    required MlxArray posEmb,
    MlxArray? mask,
  }) {
    final qProj = _linearQ(q);
    final kProj = _linearK(k);
    final vProj = _linearV(v);
    final pProjRaw = _linearPos(posEmb);

    final batch = qProj.shape[0];
    final qSeq = qProj.shape[1];
    final kSeq = kProj.shape[1];
    final posLen = pProjRaw.shape[1];

    final MlxArray pProj;
    if (pProjRaw.shape[0] == 1 && batch > 1) {
      pProj = broadcast(pProjRaw, to: <int>[batch, posLen, nFeat]);
      pProjRaw.dispose();
    } else {
      pProj = pProjRaw;
    }

    final qHeads = qProj.reshaped(<int>[batch, qSeq, nHead, headDim]);
    qProj.dispose();
    final posBiasU = paramOf('pos_bias_u')!;
    final posBiasV = paramOf('pos_bias_v')!;
    final qUsum = add(qHeads, posBiasU);
    final qU = qUsum.transposed(<int>[0, 2, 1, 3]);
    qUsum.dispose();
    final qVsum = add(qHeads, posBiasV);
    final qV = qVsum.transposed(<int>[0, 2, 1, 3]);
    qVsum.dispose();
    qHeads.dispose();

    final kReshaped = kProj.reshaped(<int>[batch, kSeq, nHead, headDim]);
    kProj.dispose();
    final kHeads = kReshaped.transposed(<int>[0, 2, 1, 3]);
    kReshaped.dispose();
    final vReshaped = vProj.reshaped(<int>[batch, kSeq, nHead, headDim]);
    vProj.dispose();
    final vHeads = vReshaped.transposed(<int>[0, 2, 1, 3]);
    vReshaped.dispose();
    final pReshaped = pProj.reshaped(<int>[batch, posLen, nHead, headDim]);
    pProj.dispose();
    final pHeads = pReshaped.transposed(<int>[0, 2, 1, 3]);
    pReshaped.dispose();

    final pT = pHeads.swappedAxes(-2, -1);
    pHeads.dispose();
    final bd0 = matmul(qV, pT);
    pT.dispose();
    qV.dispose();
    final bd1 = relShift(bd0);
    bd0.dispose();
    final bdSliced = bd1.sliceAxis(3, begin: 0, end: kSeq);
    bd1.dispose();
    var matrixBd = multiply(bdSliced, MlxArray.scalar(scale));
    bdSliced.dispose();
    if (mask != null) {
      final masked = add(matrixBd, mask);
      matrixBd.dispose();
      matrixBd = masked;
    }

    final attended = scaledDotProductAttention(
      qU,
      kHeads,
      vHeads,
      scale: scale,
      mask: matrixBd,
    );
    qU.dispose();
    kHeads.dispose();
    vHeads.dispose();
    matrixBd.dispose();
    final attendedT = attended.transposed(<int>[0, 2, 1, 3]);
    attended.dispose();
    final merged = attendedT.reshaped(<int>[batch, qSeq, nHead * headDim]);
    attendedT.dispose();
    final out = _linearOut(merged);
    merged.dispose();
    return out;
  }
}

/// Relative-position sinusoidal encoding table (NemoAttention.swift
/// `NemoRelPositionalEncoding`, parakeet-mlx `RelPositionalEncoding`).
///
/// The `[1, 2*maxLen-1, dModel]` table is host-computed (it carries no
/// checkpoint weights). [call] scales the input by `sqrt(dModel)` when
/// `scaleInput` is set (else 1.0) and returns the centered `[1, 2L-1, dModel]`
/// window for an input of length `L`.
class NemoRelPositionalEncoding {
  NemoRelPositionalEncoding(this.dModel,
      {this.maxLen = 5000, bool scaleInput = true})
      : scale = scaleInput ? math.sqrt(dModel.toDouble()) : 1.0 {
    _pe = _computePe(dModel, maxLen);
  }

  final int dModel;
  int maxLen;
  final double scale;
  late MlxArray _pe;

  static MlxArray _computePe(int dModel, int maxLen) {
    final rows = 2 * maxLen - 1;
    final values = Float32List(rows * dModel);
    final logDiv = math.log(10000.0) / dModel;
    for (var r = 0; r < rows; r++) {
      final pos = (maxLen - 1 - r).toDouble();
      for (var c = 0; c < dModel; c += 2) {
        final div = math.exp(-c * logDiv);
        final angle = pos * div;
        values[r * dModel + c] = math.sin(angle);
        if (c + 1 < dModel) {
          values[r * dModel + c + 1] = math.cos(angle);
        }
      }
    }
    return MlxArray.fromFloat32(values, <int>[1, rows, dModel]);
  }

  /// Returns `(scaledX, posEmb)` for input [x] shaped `[B, L, dModel]`.
  (MlxArray, MlxArray) call(MlxArray x, {int offset = 0}) {
    final inputLength = x.shape[1] + offset;
    if (inputLength > maxLen) {
      maxLen = inputLength + 1;
      _pe.dispose();
      _pe = _computePe(dModel, maxLen);
    }
    final scaledX = multiply(x, MlxArray.scalar(scale));
    final bufferLen = _pe.shape[1];
    final start = bufferLen ~/ 2 - (inputLength - 1);
    final end = bufferLen ~/ 2 + (inputLength - 1) + 1;
    final posEmb = _pe.sliceAxis(1, begin: start, end: end);
    return (scaledX, posEmb);
  }
}
