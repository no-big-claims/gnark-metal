//go:build !(darwin && arm64 && cgo) || noasm || noadx

package bn254

import (
	"errors"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

const metalMsmThreshold = 4096

func metalMultiExpAvailable() bool { return false }

func metalMultiExpG1Required(_ *G1Jac, _ []G1Affine, _ []fr.Element) error {
	return errors.New("Metal GPU MSM is required but unavailable")
}

// MetalRequiredPreflight reports Metal unavailability on non-Apple-Silicon builds.
func MetalRequiredPreflight() error {
	return errors.New("Metal GPU MSM is required but unavailable")
}
