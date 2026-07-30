/// Window cutting + raw-window serialization shared by the Smart Turn replay
/// harness (`bin/turn_replay.dart`) and the parity gate
/// (`test/smart_turn_parity_test.dart`).
///
/// Port of the two private helpers in ectos
/// `Tests/EctosTests/TurnReplayHarness.swift` — `extractWindows`
/// (TurnReplayHarness.swift:366-380) and `writeRawFloats`
/// (TurnReplayHarness.swift:382-389). They live in `lib/src/` rather than in
/// `bin/` because the parity test asserts the Dart harness re-derives the SWIFT
/// harness's exact window bytes, which only means something if both sides run
/// the same code path.
///
/// Library-private (not in the package barrel): this is harness plumbing, not
/// part of the public API.
library;

import 'dart:typed_data';

/// The 16 kHz timeline both harnesses report window offsets in.
const int kTurnSampleRate = 16000;

/// The classifier window length both harnesses cut, in seconds.
const int kTurnWindowSeconds = 8;

/// One extracted classifier window and where in the file it starts.
class TurnReplayWindow {
  const TurnReplayWindow(this.offsetSeconds, this.samples);

  /// The window's START offset in the source file, in seconds.
  final double offsetSeconds;

  /// Mono float32 samples at [kTurnSampleRate].
  final Float32List samples;
}

/// Up to [count] windows spread evenly over [samples].
///
/// Faithful port of the Swift's `extractWindows`, quirks included, so a Dart
/// probs file lines up window-for-window with a Swift one:
///
///   * the stride is `samples.length / count`, and each window ENDS on a stride
///     boundary, so the first windows are SHORTER than [windowSeconds] (they
///     start at sample 0) — that is what exercises the front-end's left-pad
///     path;
///   * `offsetSeconds` is the window's start, so those head windows all report
///     `0.0`;
///   * clips shorter than one second yield nothing.
List<TurnReplayWindow> turnReplayWindows(
  Float32List samples, {
  int count = 20,
  int sampleRate = kTurnSampleRate,
  int windowSeconds = kTurnWindowSeconds,
}) {
  final windowSamples = windowSeconds * sampleRate;
  if (samples.length < sampleRate || count <= 0) return <TurnReplayWindow>[];
  final stride = (samples.length ~/ count).clamp(1, samples.length);
  final windows = <TurnReplayWindow>[];
  var end = stride < samples.length ? stride : samples.length;
  while (windows.length < count && end <= samples.length) {
    final begin = end - windowSamples < 0 ? 0 : end - windowSamples;
    windows.add(
      TurnReplayWindow(
        begin / sampleRate,
        Float32List.fromList(Float32List.sublistView(samples, begin, end)),
      ),
    );
    if (end == samples.length) break;
    end = end + stride < samples.length ? end + stride : samples.length;
  }
  return windows;
}

/// Encodes [samples] as the harnesses' raw `win_NN.f32` payload: little-endian
/// float32, no header.
Uint8List encodeRawWindow(Float32List samples) {
  final bytes = Uint8List(samples.length * 4);
  final view = ByteData.view(bytes.buffer);
  for (var i = 0; i < samples.length; i++) {
    view.setFloat32(i * 4, samples[i], Endian.little);
  }
  return bytes;
}
