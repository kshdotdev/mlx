.PHONY: setup test test-e2e analyze

setup:
	bash tools/build_mlx_c.sh
	dart pub get

test:
	dart test

test-e2e:
	dart test -t e2e

analyze:
	dart analyze
