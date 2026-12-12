#!/usr/bin/env python3
"""Stage pinned Go modules with required BN254 G1 Metal dispatch."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRYPTO = "github.com/consensys/gnark-crypto"
PROFILES = {
    "fork-20251217": {
        "gnark": (
            "github.com/p4u/gnark",
            "v0.0.0-20251217225531-cd7874155e26",
            "h1:5oL3XRAaCTzz3v3PvgnUQPuFG3VMP7XAxKEUL9091AA=",
        ),
        "crypto": (
            CRYPTO,
            "v0.19.3-0.20251115174214-022ec58e8c19",
            "h1:uUbFaofcFwkv5T/zbR/Gyfm06v84Rua9a1xv9VZrPAA=",
        ),
        "patch": "gnark-proving-decode.patch",
        "anchor": "// should we recursively split the msm in half? (see below)",
    },
    "gnark-0.16.4": {
        "gnark": (
            "github.com/consensys/gnark",
            "v0.16.4",
            "h1:CFhjc70ns/ChmwDOUeCp8edHj6t6HO+8S9ny0kFrG9Q=",
        ),
        "crypto": (
            CRYPTO,
            "v0.21.1-0.20260913224755-1409fe592052",
            "h1:iw/l5FVYu5PctRwOyooaOjqVWKomojbK+L9u84B9iXM=",
        ),
        "patch": "gnark-0164-proving-decode.patch",
        "anchor": "// if nbTasks is not set, use all available CPUs",
        "toolchain": "go1.26.9",
    },
}

DISPATCH = """\t// Eligible MSMs must execute on Metal.
\tif nbPoints >= metalMsmThreshold {
\t\tif !metalMultiExpAvailable() {
\t\t\treturn nil, errors.New("Metal GPU MSM is required but unavailable")
\t\t}
\t\tif err := metalMultiExpG1Required(p, points, scalars); err != nil {
\t\t\treturn nil, err
\t\t}
\t\treturn p, nil
\t}

"""


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def module(pin, destination, env):
    name, version, _ = pin
    record = json.loads(
        subprocess.check_output(
            ["go", "mod", "download", "-json", name + "@" + version],
            cwd=destination.parent,
            env=env,
        )
    )
    if (record["Path"], record["Version"], record["Sum"]) != pin:
        raise ValueError(f"Go module checksum or version mismatch for {name}@{version}")
    shutil.copytree(record["Dir"], destination)
    for path in [destination, *destination.rglob("*")]:
        path.chmod(path.stat().st_mode | 0o200)
    return Path(record["Dir"])


def prepare(profile, output, decoder=False, portable=False, metallib=None):
    spec = PROFILES[profile]
    if not portable and (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Metal compilation requires Apple Silicon macOS")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"fresh output required: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GOWORK="off", GO111MODULE="on")
    if "toolchain" in spec:
        env["GOTOOLCHAIN"] = spec["toolchain"]
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "modules"
        stage.mkdir()
        crypto = stage / "gnark-crypto-local"
        module(spec["crypto"], crypto, env)
        pkg = crypto / "ecc/bn254"
        msm = pkg / "multiexp.go"
        text = msm.read_text()
        start = text.index("func (p *G1Jac) MultiExp(")
        end = text.index("\nfunc ", start + 1)
        body = text[start:end]
        anchor = "\t" + spec["anchor"]
        if body.count(anchor) != 1 or "metalMultiExpG1Required" in body:
            raise ValueError("unexpected upstream G1 MultiExp implementation")
        msm.write_text(
            text[:start] + body.replace(anchor, DISPATCH + anchor) + text[end:]
        )
        for hook in (ROOT / "hooks").glob("*.go"):
            shutil.copy2(hook, pkg)
        if not portable:
            native = pkg / "metal_msm"
            shutil.copytree(ROOT / "native", native)
            command = [
                "bash",
                str(ROOT / "packaging/compile_metal.sh"),
                str(ROOT / "shaders"),
                str(native),
            ]
            if metallib:
                command.append(str(metallib.resolve()))
            subprocess.run(
                command, check=True, env=dict(env, GNARK_METAL_PYTHON=sys.executable)
            )
        if decoder:
            proving = stage / "gnark-local"
            upstream = module(spec["gnark"], proving, env)
            patch = ROOT / "patches" / spec["patch"]
            subprocess.run(
                ["patch", "-F", "0", "--batch", "--forward", "-p1", "-i", str(patch)],
                cwd=proving,
                check=True,
            )
            if profile == "gnark-0.16.4":
                for name in (
                    "std/algebra/emulated/sw_emulated/point.go",
                    "std/math/emulated/field_assert.go",
                ):
                    if sha(proving / name) != sha(upstream / name):
                        raise ValueError(f"upstream arithmetic changed: {name}")
        record = {
            "profile": profile,
            "gnark_crypto_version": spec["crypto"][1],
            "gnark_version": spec["gnark"][1],
            "proving_decoder": decoder,
            "native_metal": not portable,
        }
        (stage / "modules.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proving-decoder", action="store_true")
    parser.add_argument(
        "--sources-only",
        action="store_true",
        help="stage Go sources for portable checks",
    )
    parser.add_argument(
        "--metallib",
        type=Path,
        help="use an explicitly provided precompiled shader library",
    )
    args = parser.parse_args()
    prepare(
        args.profile, args.out, args.proving_decoder, args.sources_only, args.metallib
    )
