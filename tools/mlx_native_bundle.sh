#!/usr/bin/env bash
#
# Canonicalizes and verifies the native MLX runtime copied into a macOS app.
# The output of `package` is deliberately unsigned. The application host owns
# nested-code signing, then runs `manifest` followed by `verify --require-signed`
# before signing the outer application bundle.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
NATIVE_VERSION="$ROOT/packages/mlx/lib/src/ffi/native_version.dart"
PINNED_TAG="$(sed -nE "s/^const String mlxcTag = '([^']+)';.*/\1/p" "$NATIVE_VERSION" 2>/dev/null | head -1)"
readonly SCRIPT_DIR ROOT NATIVE_VERSION PINNED_TAG
readonly MANIFEST_NAME='.mlx_c_version'
readonly BUNDLE_FORMAT='mlx-native-bundle-v1'
readonly FIXED_MTIME='198001010000'
readonly REQUIRED_ARTIFACTS=(
  'libmlxc.dylib'
  'libmlxc_dart_shim.dylib'
  'libmlx.dylib'
  'mlx.metallib'
)
readonly REQUIRED_DYLIBS=(
  'libmlxc.dylib'
  'libmlxc_dart_shim.dylib'
  'libmlx.dylib'
)

CLEANUP_DIRECTORY=''
CLEANUP_FILE=''

cleanup() {
  if [ -n "$CLEANUP_FILE" ]; then
    case "$(basename "$CLEANUP_FILE")" in
      .mlx_c_version.partial.*) rm -f -- "$CLEANUP_FILE" ;;
    esac
  fi
  if [ -n "$CLEANUP_DIRECTORY" ]; then
    case "$(basename "$CLEANUP_DIRECTORY")" in
      .mlx-native-bundle.*) rm -rf -- "$CLEANUP_DIRECTORY" ;;
    esac
  fi
}

trap cleanup EXIT

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'USAGE'
Usage:
  tools/mlx_native_bundle.sh package SOURCE_DIRECTORY OUTPUT_DIRECTORY
  tools/mlx_native_bundle.sh manifest BUNDLE_DIRECTORY
  tools/mlx_native_bundle.sh verify [--require-signed] [--team-id TEAM_ID] BUNDLE_DIRECTORY

Commands:
  package   Copy and canonicalize the four arm64 runtime artifacts, remove
            code signatures, write a deterministic manifest, and publish the
            output directory atomically. OUTPUT_DIRECTORY must not exist.
  manifest  Atomically regenerate hashes after the application host signs the
            nested dylibs. Static bundle checks run before the manifest update.
  verify    Check manifest hashes, arm64 architecture, install names, local
            dependency paths, absence of rpaths, and optional host signatures.

`package` never signs code. A release host should sign the three dylibs, run
`manifest`, run `verify --require-signed` (optionally with `--team-id`), and
only then sign the outer application bundle.
USAGE
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command '$1' is not available"
}

require_macos_tools() {
  [ "$(uname -s)" = 'Darwin' ] || die 'native MLX bundles can only be prepared on macOS'
  [ "$(uname -m)" = 'arm64' ] || die "bundle tooling requires an arm64 host; detected $(uname -m)"
  local command
  for command in codesign file install_name_tool lipo otool shasum xattr; do
    require_command "$command"
  done
  [ -n "$PINNED_TAG" ] || die "could not read mlxcTag from $NATIVE_VERSION"
}

is_required_artifact() {
  case "$1" in
    libmlxc.dylib|libmlxc_dart_shim.dylib|libmlx.dylib|mlx.metallib) return 0 ;;
    *) return 1 ;;
  esac
}

is_required_dylib() {
  case "$1" in
    libmlxc.dylib|libmlxc_dart_shim.dylib|libmlx.dylib) return 0 ;;
    *) return 1 ;;
  esac
}

manifest_values() {
  local manifest="$1"
  local key="$2"
  awk -F= -v wanted="$key" '$1 == wanted { print substr($0, index($0, "=") + 1) }' "$manifest"
}

required_manifest_value() {
  local manifest="$1"
  local key="$2"
  local values
  local count
  values="$(manifest_values "$manifest" "$key")"
  count="$(printf '%s\n' "$values" | awk 'NF { count++ } END { print count + 0 }')"
  [ "$count" -eq 1 ] || die "$manifest must contain exactly one non-empty $key entry"
  printf '%s\n' "$values"
}

optional_manifest_value() {
  local manifest="$1"
  local key="$2"
  local values
  local count
  values="$(manifest_values "$manifest" "$key")"
  count="$(printf '%s\n' "$values" | awk 'NF { count++ } END { print count + 0 }')"
  [ "$count" -le 1 ] || die "$manifest contains duplicate $key entries"
  printf '%s\n' "$values"
}

sha256_file() {
  shasum -a 256 "$1" | awk '{ print $1 }'
}

assert_regular_file() {
  local path="$1"
  local description="$2"
  [ -f "$path" ] || die "missing $description at $path"
  [ ! -L "$path" ] || die "$description must not be a symbolic link: $path"
  [ -s "$path" ] || die "$description is empty: $path"
}

assert_required_files() {
  local directory="$1"
  local require_manifest="$2"
  [ -d "$directory" ] || die "bundle directory does not exist: $directory"
  [ ! -L "$directory" ] || die "bundle directory must not be a symbolic link: $directory"

  local artifact
  for artifact in "${REQUIRED_ARTIFACTS[@]}"; do
    assert_regular_file "$directory/$artifact" "required artifact $artifact"
  done
  if [ "$require_manifest" = 'yes' ]; then
    assert_regular_file "$directory/$MANIFEST_NAME" "required manifest $MANIFEST_NAME"
  fi
}

assert_no_unexpected_files() {
  local directory="$1"
  local path
  local name
  while IFS= read -r path; do
    name="$(basename "$path")"
    if ! is_required_artifact "$name" && [ "$name" != "$MANIFEST_NAME" ]; then
      die "unexpected file in native bundle: $name"
    fi
  done < <(find "$directory" -mindepth 1 -maxdepth 1 -print | LC_ALL=C sort)
}

install_id() {
  otool -D "$1" | sed -n '2p'
}

dylib_dependencies() {
  otool -L "$1" |
    sed -n '2,$s/^[[:space:]]*\([^[:space:]]*\).*/\1/p'
}

dylib_rpaths() {
  otool -l "$1" |
    awk '$1 == "cmd" && $2 == "LC_RPATH" { getline; getline; print $2 }'
}

assert_arm64_dylibs() {
  local directory="$1"
  local name
  local path
  local description
  local architectures
  for name in "${REQUIRED_DYLIBS[@]}"; do
    path="$directory/$name"
    description="$(file -b "$path")"
    case "$description" in
      *'Mach-O 64-bit dynamically linked shared library'*) ;;
      *) die "$name is not a Mach-O 64-bit dynamic library: $description" ;;
    esac
    architectures="$(lipo -archs "$path")"
    [ "$architectures" = 'arm64' ] ||
      die "$name must contain only arm64; found: $architectures"
  done
}

assert_macos_metallib() {
  local path="$1/mlx.metallib"
  local description
  description="$(file -b "$path")"
  case "$description" in
    *'MetalLib executable (MacOS)'*) ;;
    *) die "mlx.metallib is not a macOS Metal library: $description" ;;
  esac
}

assert_install_names_and_dependencies() {
  local directory="$1"
  local name
  local path
  local expected_id
  local actual_id
  local dependency
  local dependency_name
  local rpath

  for name in "${REQUIRED_DYLIBS[@]}"; do
    path="$directory/$name"
    expected_id="@rpath/$name"
    actual_id="$(install_id "$path")"
    [ "$actual_id" = "$expected_id" ] ||
      die "$name has install name '$actual_id'; expected '$expected_id'"

    while IFS= read -r rpath; do
      [ -z "$rpath" ] || die "$name contains forbidden LC_RPATH '$rpath'"
    done < <(dylib_rpaths "$path")

    while IFS= read -r dependency; do
      [ -n "$dependency" ] || continue
      [ "$dependency" = "$actual_id" ] && continue
      case "$dependency" in
        @loader_path/*)
          dependency_name="${dependency#@loader_path/}"
          is_required_dylib "$dependency_name" ||
            die "$name references unknown bundled dependency '$dependency'"
          [ -f "$directory/$dependency_name" ] ||
            die "$name references missing bundled dependency '$dependency_name'"
          ;;
        /System/Library/*|/usr/lib/*) ;;
        /opt/homebrew/*|/usr/local/*)
          die "$name contains forbidden Homebrew/local dependency '$dependency'"
          ;;
        *)
          die "$name contains external or unresolved dependency '$dependency'"
          ;;
      esac
    done < <(dylib_dependencies "$path")
  done
}

assert_static_bundle() {
  local directory="$1"
  local require_manifest="$2"
  assert_required_files "$directory" "$require_manifest"
  if [ "$require_manifest" = 'yes' ]; then
    assert_no_unexpected_files "$directory"
  fi
  assert_arm64_dylibs "$directory"
  assert_macos_metallib "$directory"
  assert_install_names_and_dependencies "$directory"
}

assert_manifest() {
  local directory="$1"
  local manifest="$directory/$MANIFEST_NAME"
  local key
  local value
  local expected
  local actual

  [ "$(required_manifest_value "$manifest" bundle_format)" = "$BUNDLE_FORMAT" ] ||
    die "$manifest has an unsupported bundle_format"
  [ "$(required_manifest_value "$manifest" target_os)" = 'macos' ] ||
    die "$manifest target_os must be macos"
  [ "$(required_manifest_value "$manifest" target_arch)" = 'arm64' ] ||
    die "$manifest target_arch must be arm64"
  [ "$(required_manifest_value "$manifest" mlx_c_tag)" = "$PINNED_TAG" ] ||
    die "$manifest mlx_c_tag does not match package pin $PINNED_TAG"
  optional_manifest_value "$manifest" mlx_core_version >/dev/null

  while IFS='=' read -r key value; do
    [ -n "$key" ] || die "$manifest contains an empty or malformed line"
    case "$key" in
      bundle_format|target_os|target_arch|mlx_c_tag|mlx_core_version|libmlxc_sha256|libmlxc_dart_shim_sha256|libmlx_sha256|mlx_metallib_sha256) ;;
      *) die "$manifest contains unsupported key '$key'" ;;
    esac
    [ -n "$value" ] || die "$manifest contains an empty value for '$key'"
  done < "$manifest"

  for key in libmlxc libmlxc_dart_shim libmlx mlx_metallib; do
    expected="$(required_manifest_value "$manifest" "${key}_sha256")"
    [[ "$expected" =~ ^[0-9a-f]{64}$ ]] ||
      die "$manifest ${key}_sha256 is not a lowercase SHA-256 digest"
    case "$key" in
      libmlxc) value='libmlxc.dylib' ;;
      libmlxc_dart_shim) value='libmlxc_dart_shim.dylib' ;;
      libmlx) value='libmlx.dylib' ;;
      mlx_metallib) value='mlx.metallib' ;;
    esac
    actual="$(sha256_file "$directory/$value")"
    [ "$actual" = "$expected" ] ||
      die "$value does not match manifest checksum ${key}_sha256"
  done
}

assert_signature() {
  local path="$1"
  local expected_team="$2"
  local details
  local actual_team

  codesign --verify --strict --verbose=2 "$path" >/dev/null 2>&1 ||
    die "$(basename "$path") does not have a valid code signature"
  details="$(codesign -d --verbose=4 "$path" 2>&1)"
  printf '%s\n' "$details" | grep -q '^Signature=adhoc$' &&
    die "$(basename "$path") has only an ad hoc signature"
  printf '%s\n' "$details" | grep -q '^Authority=' ||
    die "$(basename "$path") does not have a certificate-backed signature"
  actual_team="$(printf '%s\n' "$details" | sed -n 's/^TeamIdentifier=//p' | head -1)"
  [ -n "$actual_team" ] && [ "$actual_team" != 'not set' ] ||
    die "$(basename "$path") signature has no TeamIdentifier"
  if [ -n "$expected_team" ] && [ "$actual_team" != "$expected_team" ]; then
    die "$(basename "$path") is signed by team $actual_team; expected $expected_team"
  fi
}

write_manifest() {
  local directory="$1"
  local mlx_core_version="$2"
  local temporary
  temporary="$(mktemp "$directory/${MANIFEST_NAME}.partial.XXXXXX")"
  CLEANUP_FILE="$temporary"

  {
    printf 'bundle_format=%s\n' "$BUNDLE_FORMAT"
    printf 'target_os=macos\n'
    printf 'target_arch=arm64\n'
    printf 'mlx_c_tag=%s\n' "$PINNED_TAG"
    [ -z "$mlx_core_version" ] || printf 'mlx_core_version=%s\n' "$mlx_core_version"
    printf 'libmlxc_sha256=%s\n' "$(sha256_file "$directory/libmlxc.dylib")"
    printf 'libmlxc_dart_shim_sha256=%s\n' "$(sha256_file "$directory/libmlxc_dart_shim.dylib")"
    printf 'libmlx_sha256=%s\n' "$(sha256_file "$directory/libmlx.dylib")"
    printf 'mlx_metallib_sha256=%s\n' "$(sha256_file "$directory/mlx.metallib")"
  } > "$temporary"
  chmod 0644 "$temporary"
  mv -f "$temporary" "$directory/$MANIFEST_NAME"
  CLEANUP_FILE=''
}

remove_signature() {
  local path="$1"
  codesign --remove-signature "$path" >/dev/null 2>&1 || true
  if codesign -d "$path" >/dev/null 2>&1; then
    die "could not remove the code signature from $path"
  fi
}

normalize_dylib() {
  local directory="$1"
  local name="$2"
  local path="$directory/$name"
  local dependency
  local dependency_name
  local rpath
  local iteration=0

  install_name_tool -id "@rpath/$name" "$path"
  while IFS= read -r dependency; do
    [ -n "$dependency" ] || continue
    dependency_name="${dependency##*/}"
    if is_required_dylib "$dependency_name" &&
      [ "$dependency_name" != "$name" ] &&
      [ "$dependency" != "@loader_path/$dependency_name" ]; then
      install_name_tool -change "$dependency" "@loader_path/$dependency_name" "$path"
    fi
  done < <(dylib_dependencies "$path")

  while :; do
    rpath="$(dylib_rpaths "$path" | head -1)"
    [ -n "$rpath" ] || break
    install_name_tool -delete_rpath "$rpath" "$path"
    iteration=$((iteration + 1))
    [ "$iteration" -lt 64 ] || die "too many LC_RPATH entries in $name"
  done
  remove_signature "$path"
}

normalize_metadata() {
  local directory="$1"
  chmod 0755 "$directory" "$directory"/*.dylib
  chmod 0644 "$directory/mlx.metallib" "$directory/$MANIFEST_NAME"
  xattr -c "$directory" >/dev/null 2>&1 || true
  local path
  for path in "$directory"/*.dylib "$directory/mlx.metallib" "$directory/$MANIFEST_NAME"; do
    xattr -c "$path" >/dev/null 2>&1 || true
    TZ=UTC touch -t "$FIXED_MTIME" "$path"
  done
  TZ=UTC touch -t "$FIXED_MTIME" "$directory"
}

package_bundle() {
  local source="$1"
  local output="$2"
  local output_parent
  local output_name
  local source_manifest
  local source_tag
  local core_version
  local staging
  local artifact

  [ -d "$source" ] || die "source directory does not exist: $source"
  source="$(cd "$source" && pwd -P)"
  source_manifest="$source/$MANIFEST_NAME"
  assert_required_files "$source" 'yes'
  source_tag="$(required_manifest_value "$source_manifest" mlx_c_tag)"
  [ "$source_tag" = "$PINNED_TAG" ] ||
    die "source mlx_c_tag=$source_tag does not match package pin $PINNED_TAG"
  core_version="$(optional_manifest_value "$source_manifest" mlx_core_version)"

  output_parent="$(dirname "$output")"
  output_name="$(basename "$output")"
  [ "$output_name" != '.' ] && [ "$output_name" != '..' ] && [ "$output_name" != '/' ] ||
    die "invalid output directory: $output"
  mkdir -p "$output_parent"
  output_parent="$(cd "$output_parent" && pwd -P)"
  output="$output_parent/$output_name"
  [ ! -e "$output" ] && [ ! -L "$output" ] ||
    die "output directory already exists: $output"
  [ "$output" != "$source" ] || die 'source and output directories must differ'

  staging="$(mktemp -d "$output_parent/.mlx-native-bundle.XXXXXX")"
  CLEANUP_DIRECTORY="$staging"
  for artifact in "${REQUIRED_ARTIFACTS[@]}"; do
    cp "$source/$artifact" "$staging/$artifact"
  done
  for artifact in "${REQUIRED_DYLIBS[@]}"; do
    normalize_dylib "$staging" "$artifact"
  done
  assert_static_bundle "$staging" 'no'
  write_manifest "$staging" "$core_version"
  assert_static_bundle "$staging" 'yes'
  assert_manifest "$staging"
  normalize_metadata "$staging"
  mv "$staging" "$output"
  CLEANUP_DIRECTORY=''
  log "Published unsigned arm64 MLX bundle at $output"
}

regenerate_manifest() {
  local directory="$1"
  local manifest="$directory/$MANIFEST_NAME"
  local tag
  local core_version

  assert_static_bundle "$directory" 'yes'
  tag="$(required_manifest_value "$manifest" mlx_c_tag)"
  [ "$tag" = "$PINNED_TAG" ] ||
    die "bundle mlx_c_tag=$tag does not match package pin $PINNED_TAG"
  core_version="$(optional_manifest_value "$manifest" mlx_core_version)"
  write_manifest "$directory" "$core_version"
  assert_manifest "$directory"
  log "Regenerated $MANIFEST_NAME after host signing"
}

verify_bundle() {
  local directory="$1"
  local require_signed="$2"
  local team_id="$3"
  local name

  assert_static_bundle "$directory" 'yes'
  assert_manifest "$directory"
  if [ "$require_signed" = 'yes' ]; then
    for name in "${REQUIRED_DYLIBS[@]}"; do
      assert_signature "$directory/$name" "$team_id"
    done
  fi
  log "Verified arm64 MLX bundle at $directory"
}

main() {
  require_macos_tools
  [ "$#" -gt 0 ] || { usage; exit 64; }
  local command="$1"
  shift
  case "$command" in
    package)
      [ "$#" -eq 2 ] || { usage; exit 64; }
      package_bundle "$1" "$2"
      ;;
    manifest)
      [ "$#" -eq 1 ] || { usage; exit 64; }
      regenerate_manifest "$1"
      ;;
    verify)
      local require_signed='no'
      local team_id=''
      while [ "$#" -gt 0 ]; do
        case "$1" in
          --require-signed)
            require_signed='yes'
            shift
            ;;
          --team-id)
            [ "$#" -ge 2 ] || die '--team-id requires a value'
            require_signed='yes'
            team_id="$2"
            shift 2
            ;;
          --*) die "unknown verify option: $1" ;;
          *) break ;;
        esac
      done
      [ "$#" -eq 1 ] || { usage; exit 64; }
      verify_bundle "$1" "$require_signed" "$team_id"
      ;;
    -h|--help|help)
      usage
      ;;
    *)
      usage
      die "unknown command: $command"
      ;;
  esac
}

main "$@"
