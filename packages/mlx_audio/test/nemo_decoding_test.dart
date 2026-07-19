// Ports the TDT decision-table oracle cases from mlx-audio-swift
// `Tests/MLXAudioSTTTests.swift` (`deterministicRNNTAndTDTControlFlow`, the TDT
// portion, ~:3050-3076). Pure host-side control-flow logic — no goldens needed;
// the expected values are copied verbatim from the Swift `#expect`s.
import 'package:mlx_audio/src/stt/parakeet/nemo_decoding.dart';
import 'package:test/test.dart';

void main() {
  group('tdtStep (ported Swift oracle table)', () {
    test('non-zero duration jump advances time and resets newSymbols', () {
      // Swift tdtStep1: token=1, blank=5, decisionIndex=1, durations=[0,2,4],
      // time=10, newSymbols=0, maxSymbols=4.
      final r = tdtStep(
        predictedToken: 1,
        blankToken: 5,
        decisionIndex: 1,
        durations: <int>[0, 2, 4],
        time: 10,
        newSymbols: 0,
        maxSymbols: 4,
      );
      expect(r.nextTime, 12);
      expect(r.nextNewSymbols, 0);
      expect(r.jump, 2);
      expect(r.emittedToken, true);
    });

    test('zero-duration at max_symbols force-advances time by one', () {
      // Swift tdtStep2: token=1, blank=5, decisionIndex=0, durations=[0,2,4],
      // time=3, newSymbols=3, maxSymbols=4 -> "zero-duration + max_symbols
      // fallback": nextTime=4, nextNewSymbols=0, jump=0.
      final r = tdtStep(
        predictedToken: 1,
        blankToken: 5,
        decisionIndex: 0,
        durations: <int>[0, 2, 4],
        time: 3,
        newSymbols: 3,
        maxSymbols: 4,
      );
      expect(r.nextTime, 4);
      expect(r.nextNewSymbols, 0);
      expect(r.jump, 0);
      expect(r.emittedToken, true);
    });

    test('blank token is not emitted but still advances time', () {
      final r = tdtStep(
        predictedToken: 5,
        blankToken: 5,
        decisionIndex: 2,
        durations: <int>[0, 2, 4],
        time: 7,
        newSymbols: 0,
        maxSymbols: 4,
      );
      expect(r.emittedToken, false);
      expect(r.jump, 4);
      expect(r.nextTime, 11);
      expect(r.nextNewSymbols, 0);
    });

    test('zero-duration below max_symbols increments newSymbols, holds time', () {
      final r = tdtStep(
        predictedToken: 1,
        blankToken: 5,
        decisionIndex: 0,
        durations: <int>[0, 2, 4],
        time: 3,
        newSymbols: 1,
        maxSymbols: 4,
      );
      expect(r.jump, 0);
      expect(r.nextTime, 3); // no advance yet
      expect(r.nextNewSymbols, 2);
    });

    test('zero-duration with null maxSymbols never force-advances', () {
      final r = tdtStep(
        predictedToken: 1,
        blankToken: 5,
        decisionIndex: 0,
        durations: <int>[0, 2, 4],
        time: 3,
        newSymbols: 99,
        maxSymbols: null,
      );
      expect(r.jump, 0);
      expect(r.nextTime, 3);
      expect(r.nextNewSymbols, 100);
    });

    test('out-of-range decisionIndex falls back to a jump of 1', () {
      final r = tdtStep(
        predictedToken: 2,
        blankToken: 5,
        decisionIndex: 9,
        durations: <int>[0, 2, 4],
        time: 0,
        newSymbols: 0,
        maxSymbols: 4,
      );
      expect(r.jump, 1);
      expect(r.nextTime, 1);
      expect(r.nextNewSymbols, 0);
    });
  });
}
