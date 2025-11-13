#! /bin/bash
set -euo pipefail

python3 build.py build_ext --inplace

so_file=$(ls binop*.so | head -n 1)
if [ -z "$so_file" ]; then
    echo "Build succeeded but no shared library found." >&2
    exit 1
fi

cp "$so_file" ../../
