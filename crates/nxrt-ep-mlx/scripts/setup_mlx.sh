#!/usr/bin/env bash
set -euo pipefail

MLX_VERSION="${MLX_VERSION:-0.33.0}"
MLX_COMMIT="${MLX_COMMIT:-e3bfb83227c593f289824ee011d1e13e1f44ceb7}"
MLXC_COMMIT="${MLXC_COMMIT:-3a6834635226a4c3d72135ade8a5cbc8fd2cfd76}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCOPED_PATCH="$SCRIPT_DIR/../patches/mlx-scoped-allocator.patch"
MLXC_PATCH="$SCRIPT_DIR/../patches/mlxc-0.33-compat.patch"
if [[ ! -f "$SCOPED_PATCH" ]]; then
  echo "Missing scoped allocator patch: $SCOPED_PATCH; use a complete checkout or published crate." >&2
  exit 1
fi
if [[ ! -f "$MLXC_PATCH" ]]; then
  echo "Missing mlx-c compatibility patch: $MLXC_PATCH; use a complete checkout or published crate." >&2
  exit 1
fi
SCOPED_PATCH_SHA256="$(shasum -a 256 "$SCOPED_PATCH" | cut -d ' ' -f 1)"
MLXC_PATCH_SHA256="$(shasum -a 256 "$MLXC_PATCH" | cut -d ' ' -f 1)"
PREFIX="${1:-$PWD/.deps/mlx-scoped}"
# Commit overrides require the matching archive digest. Never reuse a source
# tree or CMake cache from an earlier invocation.
MLX_SHA256="${MLX_SHA256:-10301139e108dc304c8b7af7bf047608abbba7c52cd0fd49e42d1ae97e5c9c8d}"
MLXC_SHA256="${MLXC_SHA256:-a68e9e5a81ef6444801d5b19523db6418dbe0e9900124902036859ce5ac494f6}"
[[ "$MLX_COMMIT" =~ ^[0-9a-f]{40}$ && "$MLXC_COMMIT" =~ ^[0-9a-f]{40}$ ]] || {
  echo "MLX source revisions must be full commit IDs" >&2
  exit 1
}
STAMP="$PREFIX/.onnxruntime-mlx-deps"

verify_install() {
  local header="$PREFIX/include/mlx/version.h"
  local ops_header="$PREFIX/include/mlx/c/ops.h"
  local fast_header="$PREFIX/include/mlx/c/fast.h"
  local mlx_major mlx_minor mlx_patch
  IFS=. read -r mlx_major mlx_minor mlx_patch <<< "$MLX_VERSION"
  [[ -f "$header" && -f "$ops_header" && -f "$fast_header" && -f "$STAMP" ]] &&
    grep -q "#define MLX_VERSION_MAJOR ${mlx_major}" "$header" &&
    grep -q "#define MLX_VERSION_MINOR ${mlx_minor}" "$header" &&
    grep -q "#define MLX_VERSION_PATCH ${mlx_patch}" "$header" &&
    grep -q "mlx_cumsum_axis(" "$ops_header" &&
    grep -q "force_fused" "$fast_header" &&
    grep -qx "MLX_VERSION=${MLX_VERSION}" "$STAMP" &&
    grep -qx "MLX_COMMIT=${MLX_COMMIT}" "$STAMP" &&
    grep -qx "MLXC_COMMIT=${MLXC_COMMIT}" "$STAMP" &&
    grep -Fxq "MLX_SHA256=$MLX_SHA256" "$STAMP" &&
    grep -Fxq "MLXC_SHA256=$MLXC_SHA256" "$STAMP" &&
    grep -qx "SCOPED_PATCH_SHA256=${SCOPED_PATCH_SHA256}" "$STAMP" &&
    grep -qx "MLXC_PATCH_SHA256=${MLXC_PATCH_SHA256}" "$STAMP" &&
    grep -q "class MLX_API ScopedAllocator" "$PREFIX/include/mlx/allocator.h" &&
    [[ -f "$PREFIX/lib/libmlx.dylib" ]] &&
    [[ -f "$PREFIX/lib/libmlxc.dylib" ]] &&
    [[ -f "$PREFIX/lib/mlx.metallib" ]]
}

fetch_github_archive() {
  local repo="$1"
  local commit="$2"
  local destination="$3"
  local digest="$4"
  [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid SHA-256 for $repo" >&2; exit 1; }
  local archive="$destination.tar.gz"
  curl -qfsSL --proto '=https' --retry 3 "https://codeload.github.com/${repo}/tar.gz/${commit}" -o "$archive"
  echo "$digest  $archive" | shasum -a 256 -c -
  mkdir "$destination"
  tar xzf "$archive" -C "$destination" --strip-components=1
}

if verify_install; then
  exit 0
fi
if [[ -d "$PREFIX" ]] && [[ -n "$(find "$PREFIX" -mindepth 1 -print -quit)" ]]; then
  echo "Existing MLX prefix does not match the pinned commits: $PREFIX" >&2
  echo "Choose a new empty prefix." >&2
  exit 1
fi

parent="${MLX_BUILD_ROOT:-${TMPDIR:-/tmp}}"
mkdir -p "$parent"
BUILD_ROOT="$(mktemp -d "$parent/nxrt-mlx.XXXXXXXX")"
trap 'rm -rf -- "$BUILD_ROOT"' EXIT
SOURCE="$BUILD_ROOT/source"
MLX_SOURCE="$BUILD_ROOT/mlx-source"
FMT_SOURCE="$BUILD_ROOT/fmt-source"
JSON_SOURCE="$BUILD_ROOT/json-source"
GGUFLIB_SOURCE="$BUILD_ROOT/gguflib-source"
METAL_CPP_ROOT="$BUILD_ROOT/metal-cpp-source"
METAL_CPP_SOURCE="$METAL_CPP_ROOT/metal-cpp"
BUILD="$BUILD_ROOT/build"
fetch_github_archive "ml-explore/mlx-c" "$MLXC_COMMIT" "$SOURCE" "$MLXC_SHA256"
fetch_github_archive "ml-explore/mlx" "$MLX_COMMIT" "$MLX_SOURCE" "$MLX_SHA256"
# Apply only the reviewed downstream patch to this fresh immutable source pin.
# Never mutate an upstream checkout or accept a partially applied patch.
export GIT_CEILING_DIRECTORIES="$(cd "$BUILD_ROOT" && pwd -P)"
git -C "$MLX_SOURCE" apply --check "$SCOPED_PATCH"
git -C "$MLX_SOURCE" apply "$SCOPED_PATCH"
git -C "$SOURCE" apply --check "$MLXC_PATCH"
git -C "$SOURCE" apply "$MLXC_PATCH"
grep -q "class MLX_API ScopedAllocator" "$MLX_SOURCE/mlx/allocator.h"
fetch_github_archive "fmtlib/fmt" "407c905e45ad75fc29bf0f9bb7c5c2fd3475976f" "$FMT_SOURCE" "2bc1fe4a5b6d5d6a614239b4ca1d520e66e152a02d3d262684d26dfd6ab3438a"
fetch_github_archive "nlohmann/json" "9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03" "$JSON_SOURCE" "0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a"
fetch_github_archive "antirez/gguf-tools" "8fa6eb65236618e28fd7710a0fba565f7faa1848" "$GGUFLIB_SOURCE" "9e30bc1eb82cc2231150d39ce37dcdd6f844d6994fba18da83fc537a487ba86f"

metal_cpp_archive="$BUILD_ROOT/metal-cpp_26.zip"
curl -qfsSL --proto '=https' "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip" \
  -o "$metal_cpp_archive"
echo "4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4  $metal_cpp_archive" \
  | shasum -a 256 -c -
mkdir -p "$METAL_CPP_ROOT"
unzip -qo "$metal_cpp_archive" -d "$METAL_CPP_ROOT"

cmake -S "$SOURCE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}" \
  -DFETCHCONTENT_SOURCE_DIR_MLX="$MLX_SOURCE" \
  -DBUILD_SHARED_LIBS=ON \
  -DMLX_C_BUILD_EXAMPLES=OFF \
  -DFETCHCONTENT_SOURCE_DIR_FMT="$FMT_SOURCE" \
  -DFETCHCONTENT_SOURCE_DIR_JSON="$JSON_SOURCE" \
  -DFETCHCONTENT_SOURCE_DIR_GGUFLIB="$GGUFLIB_SOURCE" \
  -DFETCHCONTENT_SOURCE_DIR_METAL_CPP="$METAL_CPP_SOURCE"
cmake --build "$BUILD" --parallel "${MLX_BUILD_JOBS:-3}"
cmake --install "$BUILD"
{
  echo "MLX_VERSION=${MLX_VERSION}"
  echo "MLX_COMMIT=${MLX_COMMIT}"
  echo "MLXC_COMMIT=${MLXC_COMMIT}"
  echo "MLX_SHA256=$MLX_SHA256"
  echo "MLXC_SHA256=$MLXC_SHA256"
  echo "SCOPED_PATCH_SHA256=${SCOPED_PATCH_SHA256}"
  echo "MLXC_PATCH_SHA256=${MLXC_PATCH_SHA256}"
} > "$STAMP"
verify_install
