import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

void main() {
  group('GenerationCancellationController', () {
    test(
      'cancellation is observable, idempotent, and throws a typed error',
      () async {
        final controller = GenerationCancellationController();
        expect(controller.token.isCancelled, isFalse);

        controller.cancel(const GenerationCancellation(reason: 'barge_in'));
        controller.cancel();

        expect(controller.token.isCancelled, isTrue);
        expect((await controller.token.whenCancelled).reason, 'barge_in');
        expect(
          controller.token.throwIfCancelled,
          throwsA(
            isA<GenerationCancelledException>().having(
              (error) => error.cancellation.reason,
              'reason',
              'barge_in',
            ),
          ),
        );
      },
    );
  });

  group('SttGenerateParameters', () {
    test('defaults mirror STTGenerateParameters.swift', () {
      const p = SttGenerateParameters();
      expect(p.maxTokens, 8192);
      expect(p.temperature, 0.0);
      expect(p.topP, 0.95);
      expect(p.topK, 0);
      expect(p.verbose, isFalse);
      expect(p.language, isNull);
      expect(p.chunkDuration, 1200.0);
      expect(p.minChunkDuration, 1.0);
      expect(p.repetitionPenalty, 1.0);
      expect(p.repetitionContextSize, 32);
    });

    test('overrides are honoured', () {
      const p = SttGenerateParameters(
        maxTokens: 100,
        temperature: 0.7,
        language: 'en',
        topK: 5,
        verbose: true,
      );
      expect(p.maxTokens, 100);
      expect(p.temperature, 0.7);
      expect(p.language, 'en');
      expect(p.topK, 5);
      expect(p.verbose, isTrue);
    });
  });

  group('TranscriptionSegment', () {
    test('holds start/end/text and optional token detail', () {
      const seg = TranscriptionSegment(
        start: 0.5,
        end: 1.25,
        text: 'hello',
        tokens: [
          AlignedToken(id: 3, text: 'hel', start: 0.5, end: 0.9),
          AlignedToken(id: 7, text: 'lo', start: 0.9, end: 1.25),
        ],
      );
      expect(seg.start, 0.5);
      expect(seg.end, 1.25);
      expect(seg.text, 'hello');
      expect(seg.tokens, hasLength(2));
      expect(seg.tokens!.first.text, 'hel');
      expect(seg.duration, closeTo(0.75, 1e-9));
    });

    test('tokens are optional', () {
      const seg = TranscriptionSegment(start: 0, end: 1, text: 'x');
      expect(seg.tokens, isNull);
    });
  });

  group('SttOutput', () {
    test('text-only construction with zeroed stats', () {
      const out = SttOutput(text: 'the quick brown fox');
      expect(out.text, 'the quick brown fox');
      expect(out.segments, isNull);
      expect(out.language, isNull);
      expect(out.promptTokens, 0);
      expect(out.generationTokens, 0);
      expect(out.totalTokens, 0);
      expect(out.promptTps, 0.0);
      expect(out.generationTps, 0.0);
      expect(out.totalTime, 0.0);
      expect(out.peakMemoryUsage, 0.0);
    });

    test('carries segments and stats', () {
      const out = SttOutput(
        text: 'hi',
        language: 'en',
        segments: [TranscriptionSegment(start: 0, end: 0.5, text: 'hi')],
        generationTokens: 2,
        totalTokens: 2,
      );
      expect(out.segments, hasLength(1));
      expect(out.language, 'en');
      expect(out.generationTokens, 2);
    });
  });
}
