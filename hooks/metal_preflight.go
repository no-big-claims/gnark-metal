//go:build darwin && arm64 && cgo && !noasm && !noadx

package bn254

import (
	"fmt"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// MetalRequiredPreflight exercises the Metal MSM device and verifies that the
// returned Jacobian point matches the expected scalar multiple of G1.
func MetalRequiredPreflight() error {
	if !metalMultiExpAvailable() {
		return fmt.Errorf("required Metal unavailable")
	}
	const n = metalMsmThreshold
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	gJac, _, gAff, _ := Generators()
	for i := range points {
		points[i] = gAff
		scalars[i].SetUint64(1)
	}
	var result G1Jac
	if err := metalMultiExpG1Required(&result, points, scalars); err != nil {
		return err
	}
	var expected G1Jac
	expected.ScalarMultiplication(&gJac, big.NewInt(n))
	if !result.Equal(&expected) {
		return fmt.Errorf("Metal preflight MSM result mismatch for %d*G", n)
	}
	return nil
}
