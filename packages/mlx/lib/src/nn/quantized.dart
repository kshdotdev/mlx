import '../core/array.dart';
import '../core/dtype.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import '../ops/ops.dart';
import '../ops/quantization.dart';
import 'embedding.dart';
import 'linear.dart';
import 'module.dart';

/// Validates that `in`-dimension [inDims] can be group-wise affine-packed with
/// [groupSize]/[bits]. Throws [ArgumentError] otherwise.
void _validatePackable(int inDims, int groupSize, int bits) {
  if (inDims % groupSize != 0) {
    throw ArgumentError(
        'QuantizedLinear/Embedding: in-dim $inDims must be divisible by '
        'groupSize $groupSize.');
  }
  if ((inDims * bits) % 32 != 0) {
    throw ArgumentError(
        'QuantizedLinear/Embedding: in-dim $inDims · bits $bits must be a '
        'multiple of 32 (uint32 packing).');
  }
}

/// The number of packed uint32 words per row for [inDims] at [bits] bits.
int _packedWidth(int inDims, int bits) => inDims * bits ~/ 32;

/// The number of quantization groups per row.
int _groupCount(int inDims, int groupSize) => inDims ~/ groupSize;

/// Affine transform `y = quantizedMatmul(x, weightᵀ) + bias` — the quantized
/// equivalent of [Linear] (python `mlx.nn.QuantizedLinear`).
///
/// Parameters, matching the packed checkpoint keys 1:1: `weight` (packed uint32
/// `[outDims, inDims·bits/32]`), `scales` and `biases` (both
/// `[outDims, inDims/groupSize]`, always registered — affine mode always emits
/// biases), and optional `bias` `[outDims]`. The constructor registers
/// correctly-shaped placeholders so a strict [Module.update] binds the packed
/// keys straight from the checkpoint.
class QuantizedLinear extends LinearLike {
  QuantizedLinear(
    int inDims,
    int outDims, {
    bool bias = true,
    this.groupSize = 64,
    this.bits = 4,
  }) {
    _validatePackable(inDims, groupSize, bits);
    param('weight',
        zeros(<int>[outDims, _packedWidth(inDims, bits)], dtype: DType.uint32));
    param('scales', zeros(<int>[outDims, _groupCount(inDims, groupSize)]));
    param('biases', zeros(<int>[outDims, _groupCount(inDims, groupSize)]));
    if (bias) param('bias', zeros(<int>[outDims]));
  }

  /// The quantization group size.
  final int groupSize;

  /// The packed bit width (4 or 8).
  final int bits;

  /// Builds a [QuantizedLinear] that reproduces [linear] up to quantization
  /// error, by running [quantize] on its float weight (the self-quantization
  /// path). The bias, if any, is carried over unquantized.
  factory QuantizedLinear.fromLinear(
    Linear linear, {
    int groupSize = 64,
    int bits = 4,
  }) {
    final w = linear.paramOf('weight')!;
    final outDims = w.shape[0];
    final inDims = w.shape[1];
    final biasArr = linear.paramOf('bias');
    final ql = QuantizedLinear(inDims, outDims,
        bias: biasArr != null, groupSize: groupSize, bits: bits);
    final q = quantize(w, groupSize: groupSize, bits: bits);
    ql.update(<String, MlxArray>{
      'weight': q.wq,
      'scales': q.scales,
      'biases': q.biases,
      'bias': ?biasArr,
    });
    return ql;
  }

  @override
  MlxArray call(MlxArray x) {
    final y = quantizedMatmul(
      x,
      paramOf('weight')!,
      paramOf('scales')!,
      paramOf('biases'),
      transpose: true,
      groupSize: groupSize,
      bits: bits,
    );
    final bias = paramOf('bias');
    if (bias == null) return y;
    final out = add(y, bias);
    y.dispose();
    return out;
  }
}

/// A lookup table with a quantized weight matrix — the quantized equivalent of
/// [Embedding] (python `mlx.nn.QuantizedEmbedding`).
///
/// Parameters: `weight` (packed uint32 `[numEmbeddings, dims·bits/32]`),
/// `scales`, `biases` (both `[numEmbeddings, dims/groupSize]`). [call] gathers
/// the row(s) at the token [indices] and dequantizes them; [asLinear] runs the
/// weight as a linear projection (the tied LM-head path — Whisper's
/// `projectToVocab`).
class QuantizedEmbedding extends EmbeddingLike {
  QuantizedEmbedding(
    int numEmbeddings,
    int dims, {
    this.groupSize = 64,
    this.bits = 4,
  }) {
    _validatePackable(dims, groupSize, bits);
    param('weight',
        zeros(<int>[numEmbeddings, _packedWidth(dims, bits)], dtype: DType.uint32));
    param('scales', zeros(<int>[numEmbeddings, _groupCount(dims, groupSize)]));
    param('biases', zeros(<int>[numEmbeddings, _groupCount(dims, groupSize)]));
  }

  /// The quantization group size.
  final int groupSize;

  /// The packed bit width (4 or 8).
  final int bits;

  /// Builds a [QuantizedEmbedding] from a float [Embedding] by quantizing its
  /// weight.
  factory QuantizedEmbedding.fromEmbedding(
    Embedding embedding, {
    int groupSize = 64,
    int bits = 4,
  }) {
    final w = embedding.paramOf('weight')!;
    final qe = QuantizedEmbedding(w.shape[0], w.shape[1],
        groupSize: groupSize, bits: bits);
    final q = quantize(w, groupSize: groupSize, bits: bits);
    qe.update(<String, MlxArray>{
      'weight': q.wq,
      'scales': q.scales,
      'biases': q.biases,
    });
    return qe;
  }

  /// Gathers the rows at [indices] (int32) and dequantizes them, returning
  /// `indices.shape + [dims]`.
  @override
  MlxArray call(MlxArray indices) {
    final s = indices.shape;
    final flat = indices.flattened();
    final wRows = take(paramOf('weight')!, flat, axis: 0);
    final scRows = take(paramOf('scales')!, flat, axis: 0);
    final biRows = take(paramOf('biases')!, flat, axis: 0);
    flat.dispose();
    final out =
        dequantize(wRows, scRows, biRows, groupSize: groupSize, bits: bits);
    wRows.dispose();
    scRows.dispose();
    biRows.dispose();
    final reshaped = out.reshaped(<int>[...s, out.shape.last]);
    out.dispose();
    return reshaped;
  }

  /// Runs the quantized weight as a linear projection `x @ weightᵀ` (tied
  /// LM head).
  MlxArray asLinear(MlxArray x) => quantizedMatmul(
        x,
        paramOf('weight')!,
        paramOf('scales')!,
        paramOf('biases'),
        transpose: true,
        groupSize: groupSize,
        bits: bits,
      );
}
