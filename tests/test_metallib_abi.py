"""Precompiled metallib inputs must match the native host kernel ABI."""

import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE_C = """
#include <stdio.h>
#include "metal_msm.h"
int main(void) {
    return metal_msm_init() == 0 ? 0 : 1;
}
"""


def _has_metal_toolchain() -> bool:
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        return False
    if not shutil.which("xcrun") or not shutil.which("clang"):
        return False
    for tool in ("metal", "metallib"):
        res = subprocess.run(
            ["xcrun", "-sdk", "macosx", "--find", tool],
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            return False
    return True


def _build_and_probe(work: Path, metallib: Path | None) -> subprocess.CompletedProcess:
    native = work / "native"
    shutil.copytree(ROOT / "native", native)
    cmd = [
        "bash",
        str(ROOT / "packaging/compile_metal.sh"),
        str(ROOT / "shaders"),
        str(native),
    ]
    if metallib is not None:
        cmd.append(str(metallib))
    subprocess.run(cmd, check=True)
    probe_c = work / "probe.c"
    probe_bin = work / "probe"
    probe_c.write_text(PROBE_C)
    subprocess.run(
        [
            "clang",
            "-O2",
            str(probe_c),
            f"-I{native}",
            f"-L{native}",
            "-lmetal_msm",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(probe_bin),
        ],
        check=True,
    )
    return subprocess.run([str(probe_bin)], capture_output=True, text=True, check=False)


@unittest.skipUnless(_has_metal_toolchain(), "requires Apple Silicon Xcode Metal tools")
class MetallibAbiTests(unittest.TestCase):
    def test_matching_and_incompatible_precompiled_metallib(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            good = _build_and_probe(root / "good", None)
            self.assertEqual(good.returncode, 0, good.stderr)

            legacy_shaders = root / "legacy-shaders"
            shutil.copytree(ROOT / "shaders", legacy_shaders)
            msm = legacy_shaders / "msm.metal"
            src = msm.read_text()
            current_sig = (
                "    constant uint&       num_windows    [[buffer(5)]],\n"
                "    constant uint&       half_buckets   [[buffer(6)]],\n"
                "    uint tid [[thread_position_in_grid]]\n"
                ") {\n"
                "    if (tid >= n) return;\n\n"
                "    for (uint w = 0; w < num_windows; w++) {"
            )
            legacy_sig = (
                "    constant uint&       w_start        [[buffer(5)]],\n"
                "    constant uint&       w_end          [[buffer(6)]],\n"
                "    constant uint&       half_buckets   [[buffer(7)]],\n"
                "    uint tid [[thread_position_in_grid]]\n"
                ") {\n"
                "    if (tid >= n) return;\n\n"
                "    for (uint w = w_start; w < w_end; w++) {"
            )
            self.assertIn(current_sig, src)
            msm.write_text(src.replace(current_sig, legacy_sig, 1))

            air = root / "legacy.air"
            metallib = root / "legacy.metallib"
            subprocess.run(
                [
                    "xcrun",
                    "-sdk",
                    "macosx",
                    "metal",
                    "-c",
                    str(msm),
                    "-o",
                    str(air),
                    f"-I{legacy_shaders}",
                    "-std=metal3.0",
                ],
                check=True,
            )
            subprocess.run(
                ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(metallib)],
                check=True,
            )

            bad = _build_and_probe(root / "bad", metallib)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("shader ABI mismatch for scatter_points", bad.stderr)
