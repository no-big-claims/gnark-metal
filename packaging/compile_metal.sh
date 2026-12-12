#!/usr/bin/env bash
set -euo pipefail
SHADER_DIR="$1"
MSM_DIR="$2"
if [[ $# -eq 3 ]]; then
  PRECOMPILED_METALLIB="$3"
  if [[ ! -f "$PRECOMPILED_METALLIB" ]]; then
    echo "precompiled shaders missing: $PRECOMPILED_METALLIB" >&2
    exit 1
  fi
  cp "$PRECOMPILED_METALLIB" "$MSM_DIR/shaders.metallib"
else
  xcrun -sdk macosx metal -c "$SHADER_DIR/msm.metal" \
    -o "$MSM_DIR/msm.air" \
    -I"$SHADER_DIR" -std=metal3.0
  xcrun -sdk macosx metallib \
    "$MSM_DIR/msm.air" \
    -o "$MSM_DIR/shaders.metallib"
  rm "$MSM_DIR/msm.air"
fi

"${GNARK_METAL_PYTHON:-python3}" - "$MSM_DIR/shaders.metallib" "$MSM_DIR/metal_shader_src.m" <<'PY'
import pathlib
import sys

data = pathlib.Path(sys.argv[1]).read_bytes()
out = pathlib.Path(sys.argv[2])
with out.open("w") as f:
    f.write("#include <stddef.h>\n")
    f.write("const unsigned char _metal_shader_lib[] = {\n")
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        f.write("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
    f.write("};\n")
    f.write(f"const size_t _metal_shader_lib_size = {len(data)};\n")
PY

(
  cd "$MSM_DIR"
  clang -c -O2 metal_msm.m -o metal_msm.o
  clang -c -O2 metal_shader_src.m -o metal_shader_src.o
  # Deterministic headers omit the build account IDs and timestamps.
  xcrun libtool -static -D -o libmetal_msm.a metal_msm.o metal_shader_src.o
)
