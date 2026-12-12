// Synthetic BN254 G1Jac.MultiExp and Groth16 benchmark for comparing unmodified
// gnark-crypto CPU against gnark-metal on the same Apple Silicon machine.
package main

import (
	"crypto/rand"
	"fmt"
	"math/big"
	"os"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type sqCircuit struct {
	Rounds int
	X      frontend.Variable
	Y      frontend.Variable `gnark:",public"`
}

func (c *sqCircuit) Define(api frontend.API) error {
	x := c.X
	for i := 0; i < c.Rounds; i++ {
		x = api.Add(api.Mul(x, x), i+1)
	}
	api.AssertIsEqual(x, c.Y)
	return nil
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func benchMSM(sizes []int) {
	maxN := sizes[len(sizes)-1]
	_, _, g1Aff, _ := bn254.Generators()
	points := make([]bn254.G1Affine, maxN)
	scalars := make([]fr.Element, maxN)

	var cur bn254.G1Jac
	cur.FromAffine(&g1Aff)
	var step bn254.G1Jac
	step.FromAffine(&g1Aff)
	step.DoubleAssign()
	for i := 0; i < maxN; i++ {
		if i == 0 {
			points[i] = g1Aff
		} else {
			cur.AddAssign(&step)
			if i%4096 == 0 {
				cur.DoubleAssign()
			}
			points[i].FromJacobian(&cur)
		}
		var b [32]byte
		_, err := rand.Read(b[:])
		must(err)
		scalars[i].SetBytes(b[:])
	}

	var warm bn254.G1Jac
	_, err := warm.MultiExp(points[:4096], scalars[:4096], ecc.MultiExpConfig{})
	must(err)

	fmt.Println("=== BN254 G1Jac.MultiExp ===")
	for _, n := range sizes {
		runs := 3
		if n >= 1<<21 {
			runs = 2
		}
		var best time.Duration
		var sum time.Duration
		var out bn254.G1Jac
		for r := 0; r < runs; r++ {
			t0 := time.Now()
			_, err := out.MultiExp(points[:n], scalars[:n], ecc.MultiExpConfig{})
			must(err)
			dt := time.Since(t0)
			if r == 0 || dt < best {
				best = dt
			}
			sum += dt
		}
		var aff bn254.G1Affine
		aff.FromJacobian(&out)
		if !aff.IsOnCurve() {
			panic("MSM result not on curve")
		}
		avg := sum / time.Duration(runs)
		fmt.Printf("MSM n=%d (2^%d): best=%v avg=%v\n", n, log2(n), best.Round(time.Microsecond*100), avg.Round(time.Microsecond*100))
	}
}

func log2(n int) int {
	k := 0
	for (1 << k) < n {
		k++
	}
	return k
}

func benchGroth16(rounds int) {
	field := ecc.BN254.ScalarField()
	y := big.NewInt(3)
	for i := 0; i < rounds; i++ {
		y.Mul(y, y).Add(y, big.NewInt(int64(i+1))).Mod(y, field)
	}
	tCompile := time.Now()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &sqCircuit{Rounds: rounds})
	must(err)
	dCompile := time.Since(tCompile)

	tSetup := time.Now()
	pk, vk, err := groth16.Setup(cs)
	must(err)
	dSetup := time.Since(tSetup)

	full, err := frontend.NewWitness(&sqCircuit{Rounds: rounds, X: 3, Y: y}, field)
	must(err)
	pub, err := full.Public()
	must(err)

	var dProveBest, dProveFirst, dVerify time.Duration
	for r := 0; r < 2; r++ {
		t0 := time.Now()
		proof, err := groth16.Prove(cs, pk, full)
		must(err)
		dt := time.Since(t0)
		if r == 0 {
			dProveFirst = dt
			dProveBest = dt
		} else if dt < dProveBest {
			dProveBest = dt
		}
		tv := time.Now()
		must(groth16.Verify(proof, vk, pub))
		dVerify = time.Since(tv)
	}
	fmt.Printf("Groth16 constraints=%d: compile=%v setup=%v prove_cold=%v prove_warm=%v verify=%v\n",
		cs.GetNbConstraints(), dCompile.Round(time.Millisecond), dSetup.Round(time.Millisecond),
		dProveFirst.Round(time.Millisecond), dProveBest.Round(time.Millisecond), dVerify.Round(time.Microsecond*100))
}

func main() {
	mode := "unknown"
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}
	fmt.Printf("MODE=%s\n", mode)
	benchMSM([]int{1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22})
	fmt.Println("=== BN254 Groth16 (gnark v0.16.4) ===")
	benchGroth16(8192)
	benchGroth16(1 << 18)
	benchGroth16(1 << 20)
}
