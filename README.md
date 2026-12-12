# Gnark Metal

> **Experimental · Independent review welcome**
>
> This project is independently developed and has not undergone a formal security or cryptographic audit. It is intended for research, benchmarking, and evaluation. Independent review is strongly encouraged before production use.
>
> **Trust boundary:** This backend accelerates prover-side computation only; it does not modify circuit constraints, guest programs, or the upstream verifier. Every generated proof is still verified by the unmodified upstream `gnark` verifier. However, prover-side bugs in Metal field/curve/MSM kernels can still cause failed or invalid proofs, edge-case arithmetic errors (e.g. carries, point-at-infinity, bucket splits), crashes, or subtle side-channel / blinding issues.
>
> **Review and testing welcome:**
> - **Cryptography & shader review:** finite-field arithmetic (`bn254.h`), fixed-window signed-digit recoding / adaptive bucket accumulation, segmented reduction, edge cases, and CGo/Objective-C memory safety.
> - **Hardware testing:** testing across M1 / M2 / M3 / M4 Macs and different unified memory sizes (16 GB to 192 GB), especially under large MSMs.
> - Please open an issue or PR for bugs, test reports, or benchmark results.

Apple Silicon Metal acceleration for BN254 G1 multi-scalar multiplication in gnark-crypto. Go callers keep using `G1Jac.MultiExp`. Calls with 4,096 or more points require Metal. Smaller calls use upstream arithmetic. An optional gnark patch adds a proving-only R1CS reader for callers that opt into it.

## Quick start

On an Apple Silicon Mac with [Xcode Metal tools, Python 3.11+, and Go](#source-build-prerequisites-on-apple-silicon-macos), prepare the `gnark-0.16.4` modules in a temporary directory and run a small Groth16 circuit (`4,609` constraints, above the `4,096`-point Metal threshold):

```sh
(
  set -e
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  mod_dir="$work/modules"
  python3 packaging/prepare.py --profile gnark-0.16.4 --out "$mod_dir"

  cat > "$work/main.go" <<'EOF'
package main

import (
	"fmt"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type squareCircuit struct {
	X frontend.Variable
	Y frontend.Variable `gnark:",public"`
}

func (c *squareCircuit) Define(api frontend.API) error {
	v := c.X
	for range 4608 {
		v = api.Mul(v, v)
	}
	api.AssertIsEqual(v, c.Y)
	return nil
}

func main() {
	field := ecc.BN254.ScalarField()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &squareCircuit{})
	if err != nil {
		panic(err)
	}
	pk, vk, err := groth16.Setup(cs)
	if err != nil {
		panic(err)
	}
	y := big.NewInt(3)
	for range 4608 {
		y.Mul(y, y).Mod(y, field)
	}
	witness, err := frontend.NewWitness(&squareCircuit{X: 3, Y: y}, field)
	if err != nil {
		panic(err)
	}
	proof, err := groth16.Prove(cs, pk, witness)
	if err != nil {
		panic(err)
	}
	pub, err := witness.Public()
	if err != nil {
		panic(err)
	}
	if err := groth16.Verify(proof, vk, pub); err != nil {
		panic(err)
	}
	fmt.Printf("verified Groth16 proof (%d constraints)\n", cs.GetNbConstraints())
}
EOF

  cd "$work"
  export GOWORK=off GOTOOLCHAIN=go1.26.9 CGO_ENABLED=1
  go mod init example.org/gnark-metal-quickstart
  go mod edit \
    -require=github.com/consensys/gnark@v0.16.4 \
    -require=github.com/consensys/gnark-crypto@v0.21.1-0.20260913224755-1409fe592052 \
    -replace="github.com/consensys/gnark-crypto=$mod_dir/gnark-crypto-local"
  go mod tidy
  GNARK_METAL_DEBUG=1 go run .
)
```

`GNARK_METAL_DEBUG=1` prints each `[gnark-metal] n=...` MSM batch to stderr before the unmodified upstream `groth16.Verify` checks the proof.

## Benchmarks

On an **Apple M2 Ultra** with 24 CPU cores and 64 GiB of unified memory, Metal took **160.3 ms** for a 1,048,576-point MSM (**1.32×** vs stock CPU) and **1.251 s** to prove a 1,048,577-constraint Groth16 circuit (**1.50×** vs stock CPU). Stock CPU was faster on the smallest workloads.

These measurements come from a 12 December 2026 run of [the synthetic benchmark](benchmarks/main.go) on this repository's initial implementation, using Go 1.26.12, gnark v0.16.4 and gnark-crypto `v0.21.1-0.20260913224755-1409fe592052`. The two builds used the same benchmark code and circuit sizes. Each process generated its own random scalars. Speedup is stock CPU time divided by Metal time. Values above 1× favor Metal.

### BN254 G1 multi-scalar multiplication

| Points | Stock CPU | Metal | Speedup |
| ---: | ---: | ---: | ---: |
| 16,384 | 6.1 ms | 20.7 ms | 0.29× |
| 65,536 | 18.8 ms | 23.6 ms | 0.80× |
| 262,144 | 63.1 ms | 62.6 ms | **1.01×** |
| 1,048,576 | 211.9 ms | 160.3 ms | **1.32×** |
| 4,194,304 | 749.9 ms | 655.5 ms | **1.14×** |

After a 4,096-point warm-up, the benchmark reports the best of three calls at each size, or two calls at 4,194,304 points. At 262,144 points the two implementations averaged 63.9 ms (CPU) and 63.3 ms (Metal). The largest input runs in four batches of 1,048,576 points to bound peak resource use.

### BN254 Groth16 proving

| Squaring circuit constraints | Stock CPU | Metal | Speedup |
| ---: | ---: | ---: | ---: |
| 8,193 | 31 ms | 84 ms | 0.37× |
| 262,145 | 531 ms | 400 ms | **1.33×** |
| 1,048,577 | 1,876 ms | 1,251 ms | **1.50×** |

Each row shows the faster of two `groth16.Prove` calls per build. Compilation, setup and verification are timed separately. The unmodified upstream gnark verifier accepted all 12 proofs.

### Reproduce the comparison

Follow the [module build instructions](#build-the-modules), then run these commands from the repository root. Both builds use upstream gnark. Only the Metal build replaces gnark-crypto.

```sh
(
  set -e
  root="$PWD"
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  cp benchmarks/main.go "$work/"
  cd "$work"
  export GOWORK=off GOTOOLCHAIN=go1.26.12 CGO_ENABLED=1
  go mod init example.org/msmbench
  go mod edit -require=github.com/consensys/gnark@v0.16.4 \
    -require=github.com/consensys/gnark-crypto@v0.21.1-0.20260913224755-1409fe592052
  go mod tidy
  go run . stock
  go mod edit -replace="github.com/consensys/gnark-crypto=$root/target/modules/gnark-crypto-local"
  go run . metal
)
```

The timing tables use `best` for MSM and `prove_warm` for Groth16. The benchmark labels the faster of both proof attempts as `prove_warm`, which can be the first call.

## Source-build prerequisites on Apple Silicon macOS

Install the full Xcode app from the Mac App Store or Apple Developer Downloads. The standalone Command Line Tools omit the Metal shader compiler. Select Xcode and review and accept its license on your Mac.

```sh
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -license
```

On Xcode 26 or newer, install the Metal Toolchain component if it is missing. [Apple’s component installation guide](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components)

```sh
xcodebuild -downloadComponent metalToolchain
```

Verify the active developer directory and both tools.

```sh
xcode-select -p
xcrun -sdk macosx --find metal
xcrun -sdk macosx --find metallib
```

Install Python 3.11 or newer and Go 1.24 or newer. The upstream 0.16.4 profile uses Go 1.26.9 through Go’s toolchain selection. With Homebrew, run `brew install go python@3.12` and use `"$(brew --prefix python@3.12)/bin/python3.12"` wherever the examples say `python3`. Rebuilding shaders needs Xcode. Running an already compiled prover uses the embedded Metal library.

## Build the modules

Run from the root of this checkout on an Apple Silicon Mac with Python 3.11+, Go and the Xcode Metal tools.

```sh
python3 packaging/prepare.py --profile gnark-0.16.4 --proving-decoder --out "$PWD/target/modules"
```

In your own Go module, require the same gnark and gnark-crypto versions as the chosen profile. Point Go at the generated modules. Replace the example path with the absolute output directory.

```sh
go mod edit -replace github.com/consensys/gnark-crypto=/absolute/path/to/modules/gnark-crypto-local
go mod edit -replace github.com/consensys/gnark=/absolute/path/to/modules/gnark-local
```

The second replacement applies when you request the proving decoder. The `gnark-0.16.4` profile builds upstream gnark v0.16.4 with its pinned gnark-crypto using Go 1.26.9. The `fork-20251217` profile provides the older p4u/gnark and gnark-crypto versions required by existing wrappers. Exact module versions and Go checksums are in [prepare.py](packaging/prepare.py).

## Developer checks

Install Ruff 0.17.6, ShellCheck, Gitleaks 8.30.1 and Go. Enable the hook once per clone from the repository root.

```sh
git config --local core.hooksPath .githooks
.githooks/pre-commit
```

The hook checks staged content for secrets, whitespace, lint and formatting errors without editing files. Run `ruff check --fix` and `ruff format` on the affected Python files, then review and stage your changes. CI runs `.githooks/pre-commit --ci` with a full history scan.

## Verification and distribution

```sh
(cd target/modules/gnark-crypto-local && GNARK_METAL_LARGE_MSM_TEST=1 go test ./ecc/bn254 -run '^TestMetalMultiExp' -count=1)
GOTOOLCHAIN=go1.26.9 bash packaging/check_go.sh "$PWD/target/modules"
python3 packaging/export_bn254_metal.py --profile gnark-0.16.4 --out target/artifact
```

Pass `--profile fork-20251217` to `packaging/export_bn254_metal.py` for the legacy fork profile. Each archive contains Go module replacements, the native Metal library, and a separate manifest with the archive checksum, emitting the `gnark-metal.bn254-artifact.v1` contract with an exact `crypto_profile`. Call `bn254.MetalRequiredPreflight()` to exercise and verify the device, or `bn254.SetMetalMSMObserver(...)` to observe completed Metal MSM batches (returning a non-nil error aborts the MSM call). Set `GNARK_METAL_DEBUG=1` to log per-MSM timings to stderr. The exported modules require no SP1, SLOP or Rust toolchain.

Original contributions are available under the [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) license. See [NOTICE](NOTICE) for third-party attribution.
