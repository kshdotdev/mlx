.PHONY: setup test test-e2e analyze

setup:
	bash tools/build_mlx_c.sh
	dart pub get

# Run each package's suite sequentially. `dart test` is per-package (it needs
# the package's own test/ dir), so the workspace fans out explicitly.
test:
	cd packages/mlx && dart test
	cd packages/mlx_audio && dart test

# L4 end-to-end transcript parity (opt-in; loads the real checkpoint).
test-e2e:
	cd packages/mlx_audio && dart test -t e2e --run-skipped

analyze:
	dart analyze
