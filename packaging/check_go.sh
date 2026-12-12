#!/usr/bin/env bash
# Check the actual patched Go packages plus a circuit using public gnark APIs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
modules=$(cd "$1" && pwd -P)
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
cd "$fixture"
go mod init example.org/gnark-metal-check
go mod edit -replace "github.com/consensys/gnark=$modules/gnark-local" \
  -replace "github.com/consensys/gnark-crypto=$modules/gnark-crypto-local"
cp "$root/tests/"*_test.go .
go mod tidy
go vet ./...
go test -count=1 -v ./...
(cd "$modules/gnark-crypto-local" && go vet ./ecc/bn254)
