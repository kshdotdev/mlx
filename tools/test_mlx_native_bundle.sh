#!/usr/bin/env bash
# Self-contained macOS smoke tests for mlx_native_bundle.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOL="$SCRIPT_DIR/mlx_native_bundle.sh"
PINNED_TAG="$(sed -nE "s/^const String mlxcTag = '([^']+)';.*/\1/p" "$ROOT/packages/mlx/lib/src/ffi/native_version.dart" | head -1)"
readonly SCRIPT_DIR ROOT TOOL PINNED_TAG

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

expect_failure() {
  local expected="$1"
  shift
  local output
  if output="$("$@" 2>&1)"; then
    die "command unexpectedly succeeded: $*"
  fi
  printf '%s\n' "$output" | grep -F "$expected" >/dev/null || {
    printf '%s\n' "$output" >&2
    die "failure did not contain: $expected"
  }
}

[ "$(uname -s)" = 'Darwin' ] || die 'tests require macOS'
[ "$(uname -m)" = 'arm64' ] || die 'tests require Apple Silicon'
for command in clang codesign diff file lipo otool shasum xcrun; do
  command -v "$command" >/dev/null 2>&1 || die "missing test dependency: $command"
done

temporary="$(mktemp -d)"
trap 'rm -rf "$temporary"' EXIT
source_directory="$temporary/source"
mkdir -p "$source_directory"

cat > "$temporary/mlx.c" <<'C'
int mlx_fixture_value(void) { return 7; }
C
cat > "$temporary/mlxc.c" <<'C'
extern int mlx_fixture_value(void);
int mlxc_fixture_value(void) { return mlx_fixture_value(); }
C
cat > "$temporary/shim.c" <<'C'
extern int mlxc_fixture_value(void);
int mlxc_dart_fixture_value(void) { return mlxc_fixture_value(); }
C
cat > "$temporary/kernel.metal" <<'METAL'
#include <metal_stdlib>
using namespace metal;
kernel void mlx_fixture(device float *values [[buffer(0)]],
                        uint index [[thread_position_in_grid]]) {
  values[index] = values[index];
}
METAL

clang -dynamiclib -arch arm64 \
  -install_name /opt/homebrew/opt/mlx/lib/libmlx.dylib \
  -o "$source_directory/libmlx.dylib" "$temporary/mlx.c"
clang -dynamiclib -arch arm64 \
  -install_name "$temporary/build/libmlxc.dylib" \
  -Wl,-rpath,/opt/homebrew/opt/mlx/lib \
  -o "$source_directory/libmlxc.dylib" \
  "$temporary/mlxc.c" "$source_directory/libmlx.dylib"
clang -dynamiclib -arch arm64 \
  -install_name @rpath/libmlxc_dart_shim.dylib \
  -Wl,-rpath,"$temporary/build" \
  -o "$source_directory/libmlxc_dart_shim.dylib" \
  "$temporary/shim.c" "$source_directory/libmlxc.dylib"
xcrun -sdk macosx metal -c "$temporary/kernel.metal" -o "$temporary/kernel.air"
xcrun -sdk macosx metallib "$temporary/kernel.air" \
  -o "$source_directory/mlx.metallib"
cat > "$source_directory/.mlx_c_version" <<MANIFEST
mlx_c_tag=$PINNED_TAG
mlx_core_version=v0.31.1
MANIFEST

first="$temporary/first"
second="$temporary/second"
"$TOOL" package "$source_directory" "$first"
"$TOOL" package "$source_directory" "$second"
"$TOOL" verify "$first"
"$TOOL" verify "$second"

diff -ru "$first" "$second"
for path in "$first"/*.dylib "$first/mlx.metallib" "$first/.mlx_c_version"; do
  [ "$(stat -f '%m' "$path")" = '315532800' ] ||
    die "non-deterministic modification time: $path"
done
[ "$(stat -f '%m' "$first")" = '315532800' ] ||
  die 'non-deterministic bundle directory modification time'

for dylib in "$first"/*.dylib; do
  [ "$(lipo -archs "$dylib")" = 'arm64' ] || die "non-arm64 dylib: $dylib"
  [ "$(otool -D "$dylib" | sed -n '2p')" = "@rpath/$(basename "$dylib")" ] ||
    die "unexpected install name: $dylib"
  ! otool -L "$dylib" | sed -n '3,$p' |
    grep -E '/opt/homebrew|/usr/local|@rpath/libmlx(c)?\.dylib' >/dev/null ||
    die "local dependency was not canonicalized: $dylib"
  ! otool -l "$dylib" | grep -A2 'cmd LC_RPATH' >/dev/null ||
    die "LC_RPATH survived canonicalization: $dylib"
  if codesign -d "$dylib" >/dev/null 2>&1; then
    die "packaged dylib should be unsigned: $dylib"
  fi
done
expect_failure 'does not have a valid code signature' \
  "$TOOL" verify --require-signed "$first"

# Signing mutates Mach-O bytes. The host must regenerate hashes afterward.
signed="$temporary/signed"
cp -R "$first" "$signed"
for dylib in "$signed"/*.dylib; do
  codesign --force --sign - "$dylib"
done
expect_failure 'does not match manifest checksum' "$TOOL" verify "$signed"
"$TOOL" manifest "$signed"
"$TOOL" verify "$signed"
expect_failure 'has only an ad hoc signature' \
  "$TOOL" verify --require-signed "$signed"

tampered="$temporary/tampered"
cp -R "$first" "$tampered"
printf 'tamper' >> "$tampered/mlx.metallib"
expect_failure 'does not match manifest checksum mlx_metallib_sha256' \
  "$TOOL" verify "$tampered"

missing_hash="$temporary/missing-hash"
cp -R "$first" "$missing_hash"
sed -i '' '/^libmlx_sha256=/d' "$missing_hash/.mlx_c_version"
expect_failure 'must contain exactly one non-empty libmlx_sha256 entry' \
  "$TOOL" verify "$missing_hash"

unexpected="$temporary/unexpected"
cp -R "$first" "$unexpected"
printf 'unexpected' > "$unexpected/debug.txt"
expect_failure 'unexpected file in native bundle: debug.txt' \
  "$TOOL" verify "$unexpected"

x86_bundle="$temporary/x86"
cp -R "$first" "$x86_bundle"
clang -dynamiclib -arch x86_64 -install_name @rpath/libmlx.dylib \
  -o "$x86_bundle/libmlx.dylib" "$temporary/mlx.c"
expect_failure 'libmlx.dylib must contain only arm64' \
  "$TOOL" verify "$x86_bundle"

# A non-bundled Homebrew dependency must fail even when the three local MLX
# links and all rpaths can otherwise be canonicalized.
bad_source="$temporary/bad-source"
cp -R "$source_directory" "$bad_source"
cat > "$temporary/forbidden.c" <<'C'
int forbidden_fixture_value(void) { return 11; }
C
cat > "$temporary/mlx_forbidden.c" <<'C'
extern int forbidden_fixture_value(void);
int mlx_fixture_value(void) { return forbidden_fixture_value(); }
C
clang -dynamiclib -arch arm64 \
  -install_name /opt/homebrew/lib/libforbidden.dylib \
  -o "$temporary/libforbidden.dylib" "$temporary/forbidden.c"
clang -dynamiclib -arch arm64 \
  -install_name /opt/homebrew/opt/mlx/lib/libmlx.dylib \
  -o "$bad_source/libmlx.dylib" \
  "$temporary/mlx_forbidden.c" "$temporary/libforbidden.dylib"
expect_failure 'contains forbidden Homebrew/local dependency' \
  "$TOOL" package "$bad_source" "$temporary/bad-output"
if find "$temporary" -maxdepth 1 -name '.mlx-native-bundle.*' | grep -q .; then
  die 'failed packaging left a staging directory behind'
fi

printf 'mlx native bundle tool tests passed\n'
