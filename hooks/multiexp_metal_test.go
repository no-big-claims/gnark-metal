//go:build darwin && arm64 && cgo && !noasm && !noadx

package bn254

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/big"
	"math/rand"
	"os"
	"runtime"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestMetalMultiExpBatchBoundariesAndFailure(t *testing.T) {
	points := make([]G1Affine, 9)
	scalars := make([]fr.Element, 9)
	g, _, _, _ := Generators()
	for i := range scalars {
		scalars[i].SetUint64(uint64(i + 1))
	}
	calls := 0
	var result G1Jac
	err := metalMultiExpG1Batched(&result, points, scalars, 4, func(p *G1Jac, pts []G1Affine, ss []fr.Element) error {
		want := []int{4, 4, 1}[calls]
		if len(pts) != want || len(ss) != want || !ss[0].Equal(&scalars[calls*4]) {
			t.Fatal("batch boundaries lost or reordered inputs")
		}
		calls++
		*p = g
		return nil
	})
	var expected G1Jac
	expected.ScalarMultiplication(&g, big.NewInt(3))
	if err != nil || calls != 3 || !result.Equal(&expected) {
		t.Fatalf("incorrect batch aggregation: calls=%d error=%v", calls, err)
	}
	calls = 0
	err = metalMultiExpG1Batched(&result, points, scalars, 4, func(p *G1Jac, _ []G1Affine, _ []fr.Element) error {
		calls++
		if calls == 2 {
			return fmt.Errorf("injected GPU failure")
		}
		*p = g
		return nil
	})
	if err == nil || calls != 2 || !result.Equal(&expected) {
		t.Fatal("failed batch must stop and leave the output untouched")
	}
}

func TestMetalMultiExpPreflightAndZeroScalars(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}
	if err := MetalRequiredPreflight(); err != nil {
		t.Fatalf("MetalRequiredPreflight failed: %v", err)
	}

	const n = 1 << 12
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	_, _, generator, _ := Generators()
	for i := range points {
		points[i] = generator
	}
	var result G1Jac
	if err := metalMultiExpG1(&result, points, scalars); err != nil {
		t.Fatalf("all-zero scalar MSM failed: %v", err)
	}
	if !result.Z.IsZero() {
		t.Fatal("MSM with all-zero scalars must return infinity")
	}
}

func TestMetalMultiExpMatchesCPUFullWidthRandomScalars(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}

	const n = 1 << 14
	rng := rand.New(rand.NewSource(0x254_2026))
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	gJac, _, gAff, _ := Generators()

	var cur G1Jac
	cur.Set(&gJac)
	var step G1Jac
	step.Double(&gJac)
	for i := range points {
		if i == 0 {
			points[i] = gAff
		} else {
			cur.AddAssign(&step)
			if i%509 == 0 {
				cur.DoubleAssign()
			}
			points[i].FromJacobian(&cur)
		}
		var raw [32]byte
		for j := range raw {
			raw[j] = byte(rng.Intn(256))
		}
		scalars[i].SetBytes(raw[:])
	}

	var cpuResult G1Jac
	_innerMsmG1(
		&cpuResult,
		10,
		points,
		scalars,
		ecc.MultiExpConfig{NbTasks: runtime.NumCPU()},
	)

	var metalResult G1Jac
	if err := metalMultiExpG1(&metalResult, points, scalars); err != nil {
		t.Fatalf("Metal MSM failed: %v", err)
	}
	if !metalResult.Equal(&cpuResult) {
		t.Fatal("Metal MSM disagrees with CPU on full-width random scalars and distinct points")
	}
}

// Opt-in real GPU regression at the production batch boundary. With identical
// generator points the expected result is independently calculated using one
// CPU scalar multiplication, rather than accidentally calling the GPU twice.
func TestMetalMultiExpLargeBatched(t *testing.T) {
	if os.Getenv("GNARK_METAL_LARGE_MSM_TEST") != "1" {
		t.Skip("set GNARK_METAL_LARGE_MSM_TEST=1 for the large GPU regression")
	}
	if !metalMultiExpAvailable() {
		t.Fatal("Metal is required for the large GPU regression")
	}
	const n = 2*metalMsmMaxBatchPoints + 123
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	g, _, generator, _ := Generators()
	var sum fr.Element
	for i := range points {
		switch {
		case i%11 == 0:
			scalars[i].SetOne()
		case i%13 == 0:
			scalars[i].SetUint64(uint64(i)*0x9e3779b97f4a7c15 + 1)
			scalars[i].Square(&scalars[i])
		default:
			scalars[i].SetUint64(uint64(i%257 + 1))
		}
		if i%7 != 0 {
			points[i] = generator
			sum.Add(&sum, &scalars[i])
		}
	}
	var expected, result G1Jac
	expected.ScalarMultiplication(&g, sum.BigInt(new(big.Int)))
	if err := metalMultiExpG1Required(&result, points, scalars); err != nil {
		t.Fatal(err)
	}
	if !result.Equal(&expected) {
		t.Fatal("batched GPU MSM disagrees with independent scalar multiplication")
	}
}

func TestMetalMultiExpMatchesCPUWithAffineInfinityPoints(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}

	const n = 1 << 12
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	_, _, generator, _ := Generators()

	for i := range points {
		if i%7 != 0 {
			points[i] = generator
		}
		scalars[i].SetUint64(uint64((i % 257) + 1))
	}

	var cpuResult G1Jac
	_innerMsmG1(
		&cpuResult,
		10,
		points,
		scalars,
		ecc.MultiExpConfig{NbTasks: runtime.NumCPU()},
	)

	var metalResult G1Jac
	if err := metalMultiExpG1(&metalResult, points, scalars); err != nil {
		t.Fatalf("Metal MSM failed: %v", err)
	}
	if !metalResult.Equal(&cpuResult) {
		t.Fatal("Metal MSM disagrees with CPU for inputs containing affine infinity")
	}
}

func TestMetalMultiExpAllAffineInfinityIsInfinity(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}

	const n = 1 << 12
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	for i := range scalars {
		scalars[i].SetUint64(uint64(i + 1))
	}

	var result G1Jac
	if err := metalMultiExpG1(&result, points, scalars); err != nil {
		t.Fatalf("Metal MSM failed: %v", err)
	}
	if !result.Z.IsZero() {
		t.Fatal("MSM over affine infinity points must return infinity")
	}
}

// Exercise multiple accumulation command buffers with nonzero upper windows
// across 2^20 - 1, exact 2^20, and 2^20 + 137 batch boundaries.
func TestMetalMultiExpMultiSliceFullWidth(t *testing.T) {
	if os.Getenv("GNARK_METAL_LARGE_MSM_TEST") != "1" {
		t.Skip("set GNARK_METAL_LARGE_MSM_TEST=1 for the large GPU regression")
	}
	if !metalMultiExpAvailable() {
		t.Fatal("Metal required")
	}
	const n = metalMsmMaxBatchPoints + 137
	points, scalars := make([]G1Affine, n), make([]fr.Element, n)
	g, _, ga, _ := Generators()
	var g2 G1Jac
	g2.Double(&g)
	var ga2 G1Affine
	ga2.FromJacobian(&g2)
	checkSizes := map[int]fr.Element{}
	var sum fr.Element
	for i := range points {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], uint64(i))
		raw := sha256.Sum256(b[:])
		scalars[i].SetBytes(raw[:])
		if i%43 != 0 {
			points[i] = ga
			sum.Add(&sum, &scalars[i])
			if i%3 == 0 {
				points[i] = ga2
				sum.Add(&sum, &scalars[i])
			}
		}
		if count := i + 1; count == metalMsmMaxBatchPoints-1 || count == metalMsmMaxBatchPoints || count == n {
			checkSizes[count] = sum
		}
	}
	for _, count := range []int{metalMsmMaxBatchPoints - 1, metalMsmMaxBatchPoints, n} {
		s := checkSizes[count]
		var want, got G1Jac
		want.ScalarMultiplication(&g, s.BigInt(new(big.Int)))
		if err := metalMultiExpG1Required(&got, points[:count], scalars[:count]); err != nil {
			t.Fatalf("count=%d: %v", count, err)
		}
		if !got.Equal(&want) {
			t.Fatalf("count=%d: mismatch with independent multiplication", count)
		}
	}
}

func TestMetalMultiExpBoundaryScalarsAndWindowEdges(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}
	gJac, _, gAff, _ := Generators()
	var negGAff G1Affine
	negGAff.Neg(&gAff)

	// Build boundary scalars covering 0, 1, r-1, 10-bit window/half-window edges,
	// multi-window carry chains, and top window (w=25) bit patterns.
	mod := fr.Modulus()
	one := big.NewInt(1)
	rMinus1 := new(big.Int).Sub(mod, one)
	rMinus2 := new(big.Int).Sub(mod, big.NewInt(2))
	carryHalf := new(big.Int)
	carryFull := new(big.Int)
	for w := 0; w < 25; w++ {
		carryHalf.Add(carryHalf, new(big.Int).Lsh(big.NewInt(512), uint(w*10)))
		carryFull.Add(carryFull, new(big.Int).Lsh(big.NewInt(1023), uint(w*10)))
	}
	carryHalf.Mod(carryHalf, mod)
	carryFull.Mod(carryFull, mod)

	edgeBigs := []*big.Int{
		big.NewInt(0),
		big.NewInt(1),
		big.NewInt(2),
		big.NewInt(511),
		big.NewInt(512),
		big.NewInt(513),
		big.NewInt(1023),
		big.NewInt(1024),
		new(big.Int).Sub(new(big.Int).Lsh(one, 20), one),
		new(big.Int).Lsh(one, 20),
		new(big.Int).Sub(new(big.Int).Lsh(one, 250), one),
		new(big.Int).Lsh(one, 250),
		new(big.Int).Lsh(one, 253),
		new(big.Int).Sub(mod, big.NewInt(1024)),
		rMinus2,
		rMinus1,
		carryHalf,
		carryFull,
	}

	const n = 1 << 12
	points := make([]G1Affine, n)
	scalars := make([]fr.Element, n)
	var cur G1Jac
	cur.Set(&gJac)
	for i := 0; i < n; i++ {
		switch i % 8 {
		case 0:
			points[i] = gAff
		case 1:
			points[i] = negGAff
		case 2:
			// affine infinity (0, 0)
		default:
			cur.AddAssign(&gJac)
			points[i].FromJacobian(&cur)
		}
		scalars[i].SetBigInt(edgeBigs[i%len(edgeBigs)])
	}

	var cpuResult, metalResult G1Jac
	_innerMsmG1(&cpuResult, 10, points, scalars, ecc.MultiExpConfig{NbTasks: runtime.NumCPU()})
	if err := metalMultiExpG1(&metalResult, points, scalars); err != nil {
		t.Fatalf("Metal MSM failed on boundary scalars: %v", err)
	}
	if !metalResult.Equal(&cpuResult) {
		t.Fatal("Metal MSM disagrees with CPU on boundary scalars and window carries")
	}

	// Exact cancellation: (n/2)*G + (n/2)*(-G) with identical full-width scalar r-1 => infinity.
	cancelPts := make([]G1Affine, n)
	cancelSca := make([]fr.Element, n)
	for i := 0; i < n; i++ {
		if i%2 == 0 {
			cancelPts[i] = gAff
		} else {
			cancelPts[i] = negGAff
		}
		cancelSca[i].SetBigInt(rMinus1)
	}
	var cancelRes G1Jac
	if err := metalMultiExpG1(&cancelRes, cancelPts, cancelSca); err != nil {
		t.Fatalf("Metal MSM failed on cancelling points: %v", err)
	}
	if !cancelRes.Z.IsZero() {
		t.Fatal("exact cancellation MSM must return point at infinity")
	}
}

func TestMetalMultiExpNativeBatchBoundAndFailurePreservesOutput(t *testing.T) {
	if !metalMultiExpAvailable() {
		t.Skip("Metal MSM is not available")
	}
	g, _, gAff, _ := Generators()

	// Pre-populate sentinel output; every failing call must leave it untouched.
	out := g
	if err := metalMultiExpG1(&out, nil, nil); err == nil || !out.Equal(&g) {
		t.Fatalf("empty input must fail without modifying output: err=%v", err)
	}
	if err := metalMultiExpG1(&out, []G1Affine{gAff}, nil); err == nil || !out.Equal(&g) {
		t.Fatalf("mismatched lengths must fail without modifying output: err=%v", err)
	}

	// Directly exceed native METAL_MSM_MAX_BATCH_POINTS (2^20 + 1) in metalMultiExpG1.
	overPts := make([]G1Affine, metalMsmMaxBatchPoints+1)
	overSca := make([]fr.Element, metalMsmMaxBatchPoints+1)
	overPts[0] = gAff
	overSca[0].SetOne()
	if err := metalMultiExpG1(&out, overPts, overSca); err == nil || !out.Equal(&g) {
		t.Fatalf("n=2^20+1 must be rejected natively without modifying output: err=%v", err)
	}

	// Observer errors must propagate and leave *p untouched.
	defer SetMetalMSMObserver(nil)
	pts := []G1Affine{gAff}
	sca := make([]fr.Element, 1)
	sca[0].SetUint64(5)
	SetMetalMSMObserver(func(MetalMSMCompletion) error {
		return fmt.Errorf("injected observer failure")
	})
	if err := metalMultiExpG1(&out, pts, sca); err == nil || !out.Equal(&g) {
		t.Fatalf("failed observer must not overwrite caller output: err=%v", err)
	}

	// Successful observer receives the batch point count and device name.
	var observed MetalMSMCompletion
	SetMetalMSMObserver(func(c MetalMSMCompletion) error {
		observed = c
		return nil
	})
	var expected G1Jac
	expected.ScalarMultiplication(&g, big.NewInt(5))
	if err := metalMultiExpG1(&out, pts, sca); err != nil {
		t.Fatalf("observer success case failed: %v", err)
	}
	if !out.Equal(&expected) || observed.Points != 1 || observed.Device == "" {
		t.Fatalf("unexpected observer result: %+v", observed)
	}

	// Clearing the observer returns to a silent no-op.
	SetMetalMSMObserver(nil)
	out = G1Jac{}
	if err := metalMultiExpG1(&out, pts, sca); err != nil || !out.Equal(&expected) {
		t.Fatalf("nil observer case failed: err=%v", err)
	}
}
