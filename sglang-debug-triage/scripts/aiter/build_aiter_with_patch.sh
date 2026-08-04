#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  build_aiter_with_patch.sh --source-dir DIR --output-dir DIR [options]

Build an isolated AITER custom-all-reduce module from a copied source tree.
The installed AITER source and JIT directory are never modified.

Required:
  --source-dir DIR          AITER source tree containing csrc/ and aiter/jit/.
  --output-dir DIR          New build artifact directory; must not exist.

Options:
  --patch FILE              Patch to apply. Defaults to the bundled end-sync fix.
  --dry-run                 Validate paths and print the build plan.
  -h, --help                Show this help.

The resulting module is written under OUTPUT_DIR/jit. Supplying that module to
a request reproducer is a separate, explicit A/B-test step.
EOF
}

source_dir=""
output_dir=""
patch_file="$SCRIPT_DIR/patches/cross-device-reduce-1stage-end-sync.patch"
dry_run=0

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --source-dir) need_value "$@"; source_dir=$2; shift 2 ;;
        --output-dir) need_value "$@"; output_dir=$2; shift 2 ;;
        --patch) need_value "$@"; patch_file=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -d "$source_dir/csrc" ]] || { echo "ERROR: AITER csrc directory not found: $source_dir/csrc" >&2; exit 2; }
[[ -f "$source_dir/csrc/include/custom_all_reduce.cuh" ]] || { echo "ERROR: custom_all_reduce.cuh not found" >&2; exit 2; }
[[ -f "$source_dir/aiter/jit/module_aiter_core.so" ]] || { echo "ERROR: module_aiter_core.so not found" >&2; exit 2; }
[[ -f "$patch_file" ]] || { echo "ERROR: patch not found: $patch_file" >&2; exit 2; }
[[ -n "$output_dir" ]] || { echo "ERROR: --output-dir is required" >&2; exit 2; }
source_dir=$(realpath -- "$source_dir")
patch_file=$(realpath -- "$patch_file")
output_dir=$(realpath -m -- "$output_dir")
[[ ! -e "$output_dir" ]] || { echo "ERROR: output directory already exists: $output_dir" >&2; exit 2; }

if ((dry_run)); then
    echo "DRY RUN: copy AITER csrc from $source_dir"
    echo "         apply patch $patch_file"
    echo "         build isolated module into $output_dir/jit"
    exit 0
fi

command -v patch >/dev/null 2>&1 || { echo "ERROR: patch command not found" >&2; exit 3; }
mkdir -p "$output_dir/jit"
source_copy=$(mktemp -d "$output_dir/source.XXXXXX")
cleanup() {
    case "$source_copy" in
        "$output_dir"/source.*) rm -rf -- "$source_copy" ;;
        *) echo "WARNING: refusing to remove unexpected temporary path: $source_copy" >&2 ;;
    esac
}
trap cleanup EXIT

cp -a -- "$source_dir/csrc" "$source_copy/csrc"
(
    cd "$source_copy"
    patch --batch --forward -p1 <"$patch_file"
)
cp -a -- "$source_dir/aiter/jit/module_aiter_core.so" "$output_dir/jit/"

env \
    AITER_META_DIR="$source_copy" \
    AITER_JIT_DIR="$output_dir/jit" \
    AITER_REBUILD=1 \
    CK_DIR="$source_dir/3rdparty/composable_kernel" \
    HIP_KITTENS_DIR="$source_dir/3rdparty/HipKittens" \
    python3 -c 'import aiter; print("patched meta_size:", aiter.meta_size())' \
    2>&1 | tee "$output_dir/build.log"

module="$output_dir/jit/module_custom_all_reduce.so"
[[ -f "$module" ]] || { echo "ERROR: patched module was not produced" >&2; exit 4; }
sha256sum "$module" >"$output_dir/module_custom_all_reduce.sha256"
sha256sum "$patch_file" >"$output_dir/patch.sha256"
git -C "$source_dir" rev-parse HEAD >"$output_dir/aiter_source_commit.txt" 2>/dev/null || true
printf '%s\n' "$patch_file" >"$output_dir/patch_source.txt"

echo "Patched AITER module: $module"
echo "The installed AITER module was not modified."
