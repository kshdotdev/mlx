#!/usr/bin/env bash
#
# Builds mlx-c (and its vendored MLX core) as shared libraries, then compiles
# the Dart FFI shim, colocating everything under packages/mlx/native/lib so the
# dylibs, the mlx.metallib, and the shim all resolve from a single directory.
#
# Apple Silicon (arm64) only. Do not run this in CI without a Metal-capable GPU.

set -euo pipefail

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --- Paths -------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Single source of truth for the pin: the `mlxcTag` constant in the Dart
# package. `dart run mlx:setup` and the L0 drift test read the same file, so the
# tag lives in exactly one place. MLXC_TAG in the environment still overrides it
# (dev escape hatch).
NATIVE_VERSION="$ROOT/packages/mlx/lib/src/ffi/native_version.dart"
PINNED_TAG="$(sed -nE "s/^const String mlxcTag = '([^']+)';.*/\1/p" "$NATIVE_VERSION" 2>/dev/null | head -1)"
MLXC_TAG="${MLXC_TAG:-${PINNED_TAG}}"
[ -n "$MLXC_TAG" ] || die "Could not read mlxcTag from $NATIVE_VERSION (and MLXC_TAG is unset)."

SRC="$ROOT/.cache/mlx-c"
BUILD_DIR="$SRC/build"
PREFIX="$ROOT/packages/mlx/native/lib"
SHIM_SRC="$ROOT/packages/mlx/native/shim/mlxc_dart_shim.c"

# --- 1/2. Preflight ----------------------------------------------------------
log "Preflight checks"
command -v git   >/dev/null 2>&1 || die "git not found in PATH."
command -v cmake >/dev/null 2>&1 || die "cmake not found in PATH. Install it (e.g. 'brew install cmake')."
command -v clang >/dev/null 2>&1 || die "clang not found in PATH. Install the Xcode command line tools."
xcode-select -p >/dev/null 2>&1 || die "Xcode command line tools not configured. Run 'xcode-select --install'."
[ "$(uname -m)" = "arm64" ] || die "This build requires Apple Silicon (arm64); detected '$(uname -m)'."

log "Using mlx-c tag: $MLXC_TAG"

# --- 3. Clone / update mlx-c -------------------------------------------------
if [ -d "$SRC/.git" ]; then
  log "Updating existing mlx-c checkout in $SRC"
  git -C "$SRC" fetch --tags --force
else
  log "Cloning mlx-c into $SRC"
  rm -rf "$SRC"
  mkdir -p "$(dirname "$SRC")"
  git clone https://github.com/ml-explore/mlx-c.git "$SRC"
fi
git -C "$SRC" checkout "$MLXC_TAG"

# --- 4. Configure + build ----------------------------------------------------
log "Configuring (CMake, Release, shared libs)"
cmake -S "$SRC" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DMLX_C_BUILD_EXAMPLES=OFF

log "Building (this compiles all of MLX and takes several minutes)"
cmake --build "$BUILD_DIR" -j"$(sysctl -n hw.ncpu)"

# --- 5. Copy artifacts -------------------------------------------------------
log "Collecting artifacts into $PREFIX"
mkdir -p "$PREFIX"

# 5a. Every produced dylib (mlx-c's libmlxc.dylib and, with BUILD_SHARED_LIBS=ON,
#     the vendored core's libmlx.dylib).
dylib_count=0
while IFS= read -r dylib; do
  cp -f "$dylib" "$PREFIX/"
  log "  copied $(basename "$dylib")"
  dylib_count=$((dylib_count + 1))
done < <(find "$BUILD_DIR" -name '*.dylib' -type f)
[ "$dylib_count" -gt 0 ] || die "No .dylib was produced under $BUILD_DIR — the build did not emit shared libraries."

# 5b. mlx.metallib — MLX resolves Metal kernels from the dylib's directory at
#     runtime, so a missing metallib is an opaque failure at first eval. Hard-fail.
metallib="$(find "$BUILD_DIR" -name 'mlx.metallib' -type f | head -1 || true)"
[ -n "$metallib" ] || die "mlx.metallib not found under $BUILD_DIR. It must sit beside the dylibs or MLX will fail at first eval. Aborting."
cp -f "$metallib" "$PREFIX/"
log "  copied mlx.metallib"

# 5c. Fix install names so everything resolves from one directory.
for dylib in "$PREFIX"/*.dylib; do
  [ -e "$dylib" ] || continue
  base="$(basename "$dylib")"
  install_name_tool -id "@rpath/$base" "$dylib"
done

# libmlxc.dylib links libmlx.dylib as `@rpath/libmlx.dylib`, resolved by an
# LC_RPATH into the build tree — rewrite it to `@loader_path/libmlx.dylib` (the
# colocated copy) so native/lib is self-contained and does not depend on the
# .cache/ build tree persisting. Catches an absolute path too; skips a reference
# that is already @loader_path.
if [ -f "$PREFIX/libmlxc.dylib" ]; then
  old_mlx_ref="$(otool -L "$PREFIX/libmlxc.dylib" | awk '{print $1}' | grep -E '/libmlx\.dylib$' | grep -v '^@loader_path/' | head -1 || true)"
  if [ -n "$old_mlx_ref" ]; then
    log "  rewriting libmlxc.dylib reference $old_mlx_ref -> @loader_path/libmlx.dylib"
    install_name_tool -change "$old_mlx_ref" "@loader_path/libmlx.dylib" "$PREFIX/libmlxc.dylib"
  fi
fi

# --- 6. Compile the Dart FFI shim into PREFIX --------------------------------
log "Compiling FFI shim (libmlxc_dart_shim.dylib)"
[ -f "$SHIM_SRC" ] || die "Shim source not found at $SHIM_SRC."
clang -shared -fPIC \
  -I "$SRC" \
  -L "$PREFIX" -lmlxc \
  -Wl,-rpath,@loader_path \
  -install_name @rpath/libmlxc_dart_shim.dylib \
  -o "$PREFIX/libmlxc_dart_shim.dylib" \
  "$SHIM_SRC"

# --- 7. Manifest -------------------------------------------------------------
log "Writing manifest ($PREFIX/.mlx_c_version)"
mlx_core_ver="$(grep -A2 'ml-explore/mlx.git' "$SRC/CMakeLists.txt" 2>/dev/null | grep -oE 'v[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1 || true)"
{
  echo "mlx_c_tag=$MLXC_TAG"
  [ -n "$mlx_core_ver" ] && echo "mlx_core_version=$mlx_core_ver"
  echo "libmlxc_sha256=$(shasum -a 256 "$PREFIX/libmlxc.dylib" | awk '{print $1}')"
  echo "libmlxc_dart_shim_sha256=$(shasum -a 256 "$PREFIX/libmlxc_dart_shim.dylib" | awk '{print $1}')"
  echo "libmlx_sha256=$(shasum -a 256 "$PREFIX/libmlx.dylib" | awk '{print $1}')"
  echo "mlx_metallib_sha256=$(shasum -a 256 "$PREFIX/mlx.metallib" | awk '{print $1}')"
} > "$PREFIX/.mlx_c_version"

# --- 8. Success summary ------------------------------------------------------
log "Build complete. Artifacts in $PREFIX:"
for f in "$PREFIX"/*.dylib "$PREFIX"/*.metallib "$PREFIX"/.mlx_c_version; do
  [ -e "$f" ] && printf '    %s\n' "$(basename "$f")"
done
