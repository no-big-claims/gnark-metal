//go:build darwin && arm64 && cgo

package gnark_test

import (
	"math/big"
	"sync"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type squares struct {
	X frontend.Variable
	Y frontend.Variable `gnark:",public"`
}

func (c *squares) Define(api frontend.API) error {
	v := c.X
	for i := 0; i < 4608; i++ {
		v = api.Mul(v, v)
	}
	api.AssertIsEqual(v, c.Y)
	return nil
}

func TestGenericGroth16Metal(t *testing.T) {
	field := ecc.BN254.ScalarField()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &squares{})
	if err != nil {
		t.Fatal(err)
	}
	pk, vk, err := groth16.Setup(cs)
	if err != nil {
		t.Fatal(err)
	}
	y := big.NewInt(3)
	for i := 0; i < 4608; i++ {
		y.Mul(y, y).Mod(y, field)
	}
	witness, err := frontend.NewWitness(&squares{X: 3, Y: y}, field)
	if err != nil {
		t.Fatal(err)
	}
	var (
		mu     sync.Mutex
		events []bn254.MetalMSMCompletion
	)
	bn254.SetMetalMSMObserver(func(c bn254.MetalMSMCompletion) error {
		mu.Lock()
		events = append(events, c)
		mu.Unlock()
		return nil
	})
	defer bn254.SetMetalMSMObserver(nil)

	proof, err := groth16.Prove(cs, pk, witness)
	if err != nil {
		t.Fatal(err)
	}
	pub, err := witness.Public()
	if err != nil {
		t.Fatal(err)
	}
	if err = groth16.Verify(proof, vk, pub); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(events) == 0 {
		t.Fatal("expected at least one Metal MSM completion")
	}
	for _, event := range events {
		if event.Points < 4096 || event.Device == "" {
			t.Fatalf("invalid Metal MSM completion event: %+v", event)
		}
	}
}
