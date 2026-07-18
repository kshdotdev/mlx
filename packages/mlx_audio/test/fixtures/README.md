# Test fixtures

Audio fixtures copied verbatim from the reference repo
[mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift) `Tests/media/`
(MIT license).

| file            | sample rate | duration | channels | format      |
|-----------------|-------------|----------|----------|-------------|
| `false-turn.wav`| 16 kHz      | ~10.16 s | mono     | PCM int16   |
| `intention.wav` | 24 kHz      | ~1.52 s  | mono     | PCM int16   |

`false-turn.wav` is 16 kHz-native so its first 2.0 s (32000 samples) drive the
log-mel L2 parity golden without any resampling — mel parity is measured on the
raw samples, and the resampler is exercised separately by property tests
(`test/audio_io_test.dart`). `intention.wav` is 24 kHz and feeds the 24k->16k
resampler property test.

These are inputs to Dart tests only; the committed goldens under
`test/goldens/dsp/` carry the expected numbers (see `tools/oracle/gen_dsp_goldens.py`).

## Model config

| file                                   | origin |
|----------------------------------------|--------|
| `parakeet_tdt_0_6b_v2_config.json`     | `mlx-community/parakeet-tdt-0.6b-v2` `config.json` (HF), fetched verbatim |

Fetched once via
`curl -sL https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v2/resolve/main/config.json`
and committed unchanged. It is the NeMo-exported model config that
`parakeet_config_test.dart` parses (`ParakeetTdtConfig.parse`); small enough to
vendor. Encoder-side goldens for the Conformer / attention modules live under
`test/goldens/parakeet/` (see `tools/oracle/gen_parakeet_goldens.py`).
