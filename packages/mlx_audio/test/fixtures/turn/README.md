# Smart Turn corpus

Two conversational WAVs for the Smart Turn v3.2 parity gate
(`test/smart_turn_parity_test.dart`, tag `weights`) and for the replay harness
(`dart run mlx_audio:turn_replay`).

| file                             | sample rate | duration  | channels | format    |
|----------------------------------|-------------|-----------|----------|-----------|
| `two_speakers_en.wav`            | 16 kHz      | ~15.48 s  | mono     | PCM int16 |
| `two_speakers_de_with_silence.wav` | 16 kHz    | ~22.03 s  | mono     | PCM int16 |

## Provenance

Copied verbatim (no re-encode, no trim) from
[`pasrom/MeetingTranscriber`](https://github.com/pasrom/MeetingTranscriber)
`app/MeetingTranscriber/Tests/Fixtures/`, MIT licensed (© 2025 pasrom), vendored
in the ectos repo under `references/meeting-transcriber/`. Both are well under
the 5 MB fixture budget (484 KB / 689 KB).

`two_speakers_en.wav` is two English speakers taking turns — the in-distribution
case. `two_speakers_de_with_silence.wav` carries long silent stretches, which is
what exercises the "silence should not read as a completed turn" behaviour and
the front-end's left-pad path.

Both are 16 kHz-native, so the harness feeds the classifier the raw samples with
no resampling — the Swift oracle's `AVAudioConverter` path and this port's
`loadAudioMono16k` both reduce to `int16 / 32768`, and the raw windows the two
harnesses write are byte-identical (asserted by the committed
`windows.sha256` digests, see below).

## Goldens

`test/goldens/smart_turn/parity/<fixture>/` holds, per fixture:

* `swift_probs.json` — the ectos Swift harness output, verbatim:
  `swift run EctosTests turn-replay parity <wav> --out <dir> --count 8`
  (run 2026-07-29 against `mlx-community/smart-turn-v3` @
  `74af1538…`, the revision pinned in `smart_turn_weights.dart`).
* `windows.sha256` — `shasum -a 256 win_*.f32` over the raw windows that same
  run wrote. The multi-megabyte `.f32` payloads are NOT committed: the WAV is,
  the window extraction is deterministic (`turnReplayWindows`, a line-for-line
  port of the Swift's `extractWindows`), and the digests prove the Dart harness
  re-derives the Swift's exact bytes.
