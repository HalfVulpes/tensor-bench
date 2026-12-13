#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$root"
build_dir="${TB_BUILD_DIR:-$root/build}"
if [[ "$build_dir" != /* ]]; then build_dir="$root/$build_dir"; fi

usage() {
    cat <<'USAGE'
Usage: ./make.sh [build|configure|rebuild|clean|test|run|help] [arguments]
  build       Configure and build (default). Extra arguments go to CMake.
  configure   Configure only. Example: ./make.sh configure -DTB_CUDA_ARCHS=120a
  clean       Clean this project's build targets. Preserve cache and reports.
  rebuild     Clean, configure and build.
  test        Build and run CTest. Extra arguments go to CTest.
  run         Build and run tensor-bench. Example: ./make.sh run --quick --json

Environment: TB_BUILD_DIR (default build), TB_CUDA_ARCHS, CMAKE_BUILD_PARALLEL_LEVEL
USAGE
}
action="${1:-build}"
if (( $# )); then shift; fi
if [[ "$action" == help || "$action" == --help || "$action" == -h ]]; then
    usage
    exit 0
fi
cache="$build_dir/CMakeCache.txt"
if [[ -f "$cache" ]] && ! grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$root" "$cache"; then
    echo "Refusing to use another project's CMake cache at $cache" >&2
    exit 2
fi

configure_project() {
    local options=()
    if [[ -n "${TB_CUDA_ARCHS:-}" ]]; then options+=("-DTB_CUDA_ARCHS=$TB_CUDA_ARCHS"); fi
    cmake -S "$root" -B "$build_dir" "${options[@]}" "$@"
}
build_project() {
    configure_project "$@"
    cmake --build "$build_dir" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
}
clean_project() {
    if [[ -f "$cache" ]]; then cmake --build "$build_dir" --target clean; fi
}

case "$action" in
    configure) configure_project "$@" ;;
    build) build_project "$@" ;;
    clean) clean_project ;;
    rebuild) clean_project; build_project "$@" ;;
    test) build_project; ctest --test-dir "$build_dir" --output-on-failure "$@" ;;
    run)
        build_project >&2
        exec "$build_dir/tensor-bench" "$@"
        ;;
    *) usage >&2; exit 2 ;;
esac
