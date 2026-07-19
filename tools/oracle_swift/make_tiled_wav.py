#!/usr/bin/env python3
"""Deterministically tile a mono 16 kHz WAV to a fixed duration.

Used to build the 45 s "tiled false-turn" fixture that exercises Whisper's
>30 s multi-chunk path on BOTH the Swift oracle and the Dart port. The output
is committed under test/goldens/e2e/whisper/ so both sides read byte-identical
audio (any tiling drift between the two loaders would break parity, so the wav
is generated ONCE here, not on the fly).

Usage:
  make_tiled_wav.py <input.wav> <output.wav> [--seconds 45]

The input must be mono, 16-bit PCM, 16 kHz (all the Swift Tests/media 16 kHz
fixtures are). The output repeats the input's samples end-to-end and trims to
exactly `seconds * 16000` samples.
"""
import argparse
import wave


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--seconds", type=float, default=45.0)
    args = ap.parse_args()

    with wave.open(args.input, "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if rate != 16000 or channels != 1 or width != 2:
        raise SystemExit(
            f"expected mono/16-bit/16 kHz, got rate={rate} ch={channels} "
            f"width={width}"
        )

    target_frames = int(round(args.seconds * rate))
    per_frame = channels * width
    src = memoryview(frames)
    n_src_frames = len(src) // per_frame
    if n_src_frames == 0:
        raise SystemExit("input has no frames")

    # Tile whole copies, then trim to exactly target_frames.
    reps = (target_frames + n_src_frames - 1) // n_src_frames
    tiled = bytes(src) * reps
    out = tiled[: target_frames * per_frame]

    with wave.open(args.output, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(out)

    print(
        f"wrote {args.output}: {target_frames} frames "
        f"({target_frames / rate:.2f} s) from {n_src_frames} source frames "
        f"x{reps} tiled"
    )


if __name__ == "__main__":
    main()
