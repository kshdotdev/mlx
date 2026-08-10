.PHONY: setup test test-e2e test-weights test-native-bundle-tools analyze

setup:
	bash tools/build_mlx_c.sh
	dart pub get

# Run each package's suite sequentially. `dart test` is per-package (it needs
# the package's own test/ dir), so the workspace fans out explicitly.
test:
	cd packages/mlx && dart test
	cd packages/mlx_audio && dart test

# L4 end-to-end suites (opt-in; loads the real checkpoints). Tag-based, so it
# covers every @Tags(['e2e']) file: STT transcript parity vs the Swift oracle
# and the TTS→ASR round-trip (test/e2e_tts_test.dart).
test-e2e:
	cd packages/mlx_audio && dart test -t e2e --run-skipped

# Real-checkpoint suites (opt-in; downloads the model safetensors). Tag-based,
# so it covers every @Tags(['weights']) file: the Parakeet, Whisper and
# PocketTTS load/generate tests. packages/mlx has no tagged tests, so this only
# fans out to packages/mlx_audio.
test-weights:
	cd packages/mlx_audio && dart test -t weights --run-skipped

# Builds tiny arm64 Mach-O/Metal fixtures and proves deterministic packaging,
# dependency canonicalization, checksum failure, and post-signing verification.
test-native-bundle-tools:
	bash tools/test_mlx_native_bundle.sh

analyze:
	dart analyze
