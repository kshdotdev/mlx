/// Pure decode-control-flow logic for the NeMo RNN-T family (TDT scope).
///
/// Dart port of `NemoDecodingLogic.swift`. This is host-side math on
/// already-materialized decisions (token id + duration/decision index) — no MLX
/// arrays cross this boundary. The decode loop materializes the joint's
/// token-argmax and duration-argmax to host ints, then calls [tdtStep] to decide
/// how far to advance time, whether to reset the per-frame symbol counter, and
/// how big the emitted token's time span is.
///
/// TDT only: `rnntStep` and `ctcSpans` from the Swift are intentionally not
/// ported here (this port targets the TDT variant). The file structure leaves
/// room for them; [TdtReductionResult] mirrors the Swift struct exactly.
library;

/// The outcome of one TDT reduction step (`NemoDecodingLogic.TDTReductionResult`).
///
/// - [nextTime]: the encoder frame index to resume at.
/// - [nextNewSymbols]: the per-frame emitted-symbol counter after this step.
/// - [jump]: the duration bin the model chose (`durations[decisionIndex]`), i.e.
///   how many frames this token spans; also the token's aligned duration in
///   frames.
/// - [emittedToken]: whether a real (non-blank) token was produced.
class TdtReductionResult {
  const TdtReductionResult({
    required this.nextTime,
    required this.nextNewSymbols,
    required this.jump,
    required this.emittedToken,
  });

  final int nextTime;
  final int nextNewSymbols;
  final int jump;
  final bool emittedToken;
}

/// One TDT reduction step (`NemoDecodingLogic.tdtStep`).
///
/// Given the argmaxed [predictedToken] (over the vocab+blank slice) and
/// [decisionIndex] (over the duration slice), advances [time] by
/// `durations[decisionIndex]` and manages the per-frame symbol counter. A
/// zero-duration jump increments [newSymbols]; once it reaches [maxSymbols] the
/// step force-advances time by one frame (breaking a would-be infinite loop on a
/// single frame) and resets the counter. An out-of-range [decisionIndex] falls
/// back to a jump of `1` (mirrors the Swift `durations.indices.contains` guard).
///
/// [emittedToken] is `predictedToken != blankToken`; the caller commits the
/// token/state only when it is true.
TdtReductionResult tdtStep({
  required int predictedToken,
  required int blankToken,
  required int decisionIndex,
  required List<int> durations,
  required int time,
  required int newSymbols,
  required int? maxSymbols,
}) {
  final jump =
      (decisionIndex >= 0 && decisionIndex < durations.length)
          ? durations[decisionIndex]
          : 1;
  var nextTime = time + jump;
  var nextNewSymbols = newSymbols + 1;

  if (jump != 0) {
    nextNewSymbols = 0;
  } else if (maxSymbols != null && nextNewSymbols >= maxSymbols) {
    nextTime += 1;
    nextNewSymbols = 0;
  }

  return TdtReductionResult(
    nextTime: nextTime,
    nextNewSymbols: nextNewSymbols,
    jump: jump,
    emittedToken: predictedToken != blankToken,
  );
}
