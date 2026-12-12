#!/usr/bin/env python3
"""Build a BN254 Metal artifact from pinned gnark and gnark-crypto sources."""

import argparse
import gzip
import json
import tarfile
import tempfile
from pathlib import Path

from prepare import PROFILES, ROOT, prepare, sha


def normalize_member(member):
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    member.pax_headers.clear()
    return member


def write_archive(archive, modules):
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        tar.add(
            modules / "gnark-local", arcname="gnark-proving", filter=normalize_member
        )
        tar.add(
            modules / "gnark-crypto-local",
            arcname="gnark-crypto-metal",
            filter=normalize_member,
        )


def export(profile, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"fresh output required: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = PROFILES[profile]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "artifact"
        stage.mkdir()
        modules = Path(tmp) / "modules"
        prepare(profile, modules, decoder=True)
        archive = stage / f"bn254-metal-{profile}.tar.gz"
        write_archive(archive, modules)
        native = modules / "gnark-crypto-local/ecc/bn254"
        value = {
            "schema": "gnark-metal.bn254-artifact.v1",
            "crypto_profile": profile,
            "gnark_module": spec["gnark"][0],
            "gnark_version": spec["gnark"][1],
            "gnark_crypto_version": spec["crypto"][1],
            "cpu_fallback": False,
            "required_msm_threshold": 4096,
            "archive": archive.name,
            "archive_sha256": sha(archive),
            "upstream_module_sums": {
                pin[0]: pin[2] for pin in (spec["gnark"], spec["crypto"])
            },
            "proving_decode_patch_sha256": sha(ROOT / "patches" / spec["patch"]),
            "native_gpu_files_sha256": {
                str(p.relative_to(native)): sha(p)
                for p in sorted(
                    [*native.glob("*metal*.go"), *(native / "metal_msm").iterdir()]
                )
                if p.is_file()
            },
            "msm_dispatch_sha256": sha(native / "multiexp.go"),
        }
        if profile == "gnark-0.16.4":
            value.update(
                security_profile="gnark-v0.16.4-upstream",
                go_toolchain=spec["toolchain"],
                upstream_arithmetic_sha256={
                    p: sha(modules / "gnark-local" / p)
                    for p in (
                        "std/algebra/emulated/sw_emulated/point.go",
                        "std/math/emulated/field_assert.go",
                    )
                },
            )
        (stage / "manifest.json").write_text(json.dumps(value, indent=2) + "\n")
        stage.rename(output)
    print(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="gnark-0.16.4")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export(args.profile, args.out)
