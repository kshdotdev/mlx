/// Isolated unit tests for the Whisper logit-suppression helpers (W1/W2 carried
/// fix): the additive `-1e9` primitives, the begin/suppress token defaults, and
/// the per-step suppression stack's ORDER — begin-suppress only at step 0, the
/// always-on suppress set every step, and the timestamp region every step.
///
/// These mirror `WhisperModel.swift`'s `suppressLogits` / `suppressFromIndex`
/// and the suppression block in `transcribeChunk`, on small synthetic logits.
library;

import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_config.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_model.dart';
import 'package:test/test.dart';

/// A fresh `[10]` logits vector filled with `fill`.
MlxArray _logits(double fill, {int length = 10}) => MlxArray.fromFloat32(
      Float32List.fromList(<double>[for (var i = 0; i < length; i++) fill]),
      <int>[length],
    );

/// A suppressed logit is dominated by the additive `-1e9` mask — the small base
/// value is swamped in float32 (`5.0 - 1e9 == -1e9`), exactly as in the Swift's
/// `Float`-mask suppression. What matters is that it lands far below any
/// unsuppressed logit, so argmax never picks it.
Matcher get _isSuppressed => lessThan(-1e8);

void main() {
  group('token-set defaults (gc present vs absent)', () {
    test('beginSuppress defaults to [eot] when no generation config', () {
      expect(whisperBeginSuppressTokens(null, 50257), <int>[50257]);
    });

    test('beginSuppress uses the generation config when present', () {
      const gc = WhisperGenerationConfig(beginSuppressTokens: <int>[220, 50257]);
      expect(whisperBeginSuppressTokens(gc, 999), <int>[220, 50257]);
    });

    test('suppress set defaults to empty when no generation config', () {
      expect(whisperSuppressTokens(null), isEmpty);
    });

    test('suppress set uses the generation config when present', () {
      const gc = WhisperGenerationConfig(suppressTokens: <int>[1, 2, 3]);
      expect(whisperSuppressTokens(gc), <int>[1, 2, 3]);
    });
  });

  group('whisperSuppressLogits (additive -1e9 at ids)', () {
    test('adds -1e9 at each in-range id, leaves the rest', () {
      final base = _logits(5.0);
      final out = whisperSuppressLogits(base, <int>[2, 4]);
      final v = out.toFloat32List();
      for (var i = 0; i < 10; i++) {
        expect(v[i], i == 2 || i == 4 ? _isSuppressed : 5.0, reason: 'i=$i');
      }
      base.dispose();
      out.dispose();
    });

    test('out-of-range ids are ignored', () {
      final base = _logits(1.0);
      final out = whisperSuppressLogits(base, <int>[-1, 10, 999]);
      final v = out.toFloat32List();
      expect(v.every((double x) => x == 1.0), isTrue);
      base.dispose();
      out.dispose();
    });

    test('empty id list is a no-op (returns the input unchanged)', () {
      final base = _logits(3.0);
      final out = whisperSuppressLogits(base, const <int>[]);
      expect(identical(out, base), isTrue);
      base.dispose();
    });
  });

  group('whisperSuppressFromIndex (additive -1e9 at >= fromIndex)', () {
    test('suppresses every index at/after fromIndex', () {
      final base = _logits(2.0);
      final out = whisperSuppressFromIndex(base, 7);
      final v = out.toFloat32List();
      for (var i = 0; i < 10; i++) {
        expect(v[i], i >= 7 ? _isSuppressed : 2.0, reason: 'i=$i');
      }
      base.dispose();
      out.dispose();
    });

    test('fromIndex at/beyond the vocab is a no-op (Swift no-op path)', () {
      final base = _logits(4.0);
      final out = whisperSuppressFromIndex(base, 10);
      expect(identical(out, base), isTrue);
      base.dispose();
    });
  });

  group('whisperApplyStepSuppression (per-step order)', () {
    // timestampBegin=7, beginSuppress=[1], suppress=[3].
    test('step 0 applies begin-suppress + suppress + timestamp region', () {
      final base = _logits(6.0);
      final out = whisperApplyStepSuppression(
        base,
        step: 0,
        beginSuppress: <int>[1],
        suppress: <int>[3],
        timestampBeginId: 7,
      );
      final v = out.toFloat32List();
      const suppressedIdx = <int>{1, 3, 7, 8, 9};
      for (var i = 0; i < 10; i++) {
        expect(v[i], suppressedIdx.contains(i) ? _isSuppressed : 6.0,
            reason: 'step0 i=$i');
      }
      base.dispose();
      out.dispose();
    });

    test('step 1 drops begin-suppress but keeps suppress + timestamp region',
        () {
      final base = _logits(6.0);
      final out = whisperApplyStepSuppression(
        base,
        step: 1,
        beginSuppress: <int>[1],
        suppress: <int>[3],
        timestampBeginId: 7,
      );
      final v = out.toFloat32List();
      // Index 1 (begin-suppress) is NOT suppressed at step 1.
      const suppressedIdx = <int>{3, 7, 8, 9};
      for (var i = 0; i < 10; i++) {
        expect(v[i], suppressedIdx.contains(i) ? _isSuppressed : 6.0,
            reason: 'step1 i=$i');
      }
      // Index 1 stays at the base value (begin-suppress dropped after step 0).
      expect(v[1], 6.0);
      base.dispose();
      out.dispose();
    });

    test('does not dispose the input (base remains usable)', () {
      final base = _logits(1.0);
      final out = whisperApplyStepSuppression(
        base,
        step: 0,
        beginSuppress: <int>[0],
        suppress: const <int>[],
        timestampBeginId: 5,
      );
      // base is still readable after the call.
      final b = base.toFloat32List();
      expect(b.every((double x) => x == 1.0), isTrue);
      base.dispose();
      out.dispose();
    });
  });
}
