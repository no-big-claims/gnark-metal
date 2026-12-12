package gnark_test

// Tests that the optional proving-only R1CS decoder preserves constraints,
// hints, and accepted witnesses, and rejects malformed calldata in both
// serial and parallel decode paths.
import (
	"bytes"
	"encoding/binary"
	"io"
	"math/big"
	"reflect"
	"runtime"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func decoderCube(_ *big.Int, inputs, outputs []*big.Int) error {
	outputs[0].Exp(inputs[0], big.NewInt(3), nil)
	return nil
}

type decoderCircuit struct {
	X frontend.Variable
	Y frontend.Variable `gnark:",public"`
}

func (c *decoderCircuit) Define(api frontend.API) error {
	z, err := api.Compiler().NewHint(decoderCube, 1, c.X)
	if err != nil {
		return err
	}
	api.AssertIsEqual(z[0], api.Mul(c.X, c.X, c.X))
	api.AssertIsEqual(c.Y, z[0])
	api.Println("debug-only", c.X)
	return nil
}

func TestProvingDecoderPreservesConstraintsAndHints(t *testing.T) {
	solver.RegisterHint(decoderCube)
	compiled, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &decoderCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	if _, err = compiled.WriteTo(&encoded); err != nil {
		t.Fatal(err)
	}
	full, proving := groth16.NewCS(ecc.BN254), groth16.NewCS(ecc.BN254)
	if _, err = full.ReadFrom(bytes.NewReader(encoded.Bytes())); err != nil {
		t.Fatal(err)
	}
	decoder, ok := proving.(interface {
		ReadFromForProving(io.Reader) (int64, error)
	})
	if !ok {
		t.Fatal("required proving decoder absent")
	}
	if _, err = decoder.ReadFromForProving(bytes.NewReader(encoded.Bytes())); err != nil {
		t.Fatal(err)
	}
	if compiled.GetNbConstraints() != full.GetNbConstraints() || full.GetNbConstraints() != proving.GetNbConstraints() ||
		compiled.GetNbPublicVariables() != proving.GetNbPublicVariables() || compiled.GetNbSecretVariables() != proving.GetNbSecretVariables() ||
		!reflect.DeepEqual(full.GetCommitments(), proving.GetCommitments()) {
		t.Fatal("decoder dropped proving data")
	}
	for _, x := range []int{0, 2, 3} {
		for _, y := range []int{x * x * x, 99} {
			witness, err := frontend.NewWitness(&decoderCircuit{X: x, Y: y}, ecc.BN254.ScalarField())
			if err != nil {
				t.Fatal(err)
			}
			for _, cs := range []constraint.ConstraintSystem{compiled, full, proving} {
				if (cs.IsSolved(witness) == nil) != (y == x*x*x) {
					t.Fatal("decoded relation changed accepted witnesses")
				}
			}
		}
	}
}

func replaceCalldataSection(base []byte, newCalldata []byte) []byte {
	// Outer wrapper: 4 x uint64 (totalLen, major, minor, patch), followed by
	// System bytes and CoeffTable bytes.
	// System header: 4 x uint64 (levelsLen, instructionsLen, calldataLen, bodyLen).
	const outerHdr = 32
	const sysHdr = 32
	versionBytes := base[8:outerHdr]
	sys := base[outerHdr:]
	levelsLen := binary.LittleEndian.Uint64(sys[0:8])
	instrLen := binary.LittleEndian.Uint64(sys[8:16])
	oldCalldataLen := binary.LittleEndian.Uint64(sys[16:24])
	bodyLen := binary.LittleEndian.Uint64(sys[24:32])

	levelsEnd := sysHdr + levelsLen
	instrEnd := levelsEnd + instrLen
	calldataEnd := instrEnd + oldCalldataLen
	bodyEnd := calldataEnd + bodyLen
	coeffTable := sys[bodyEnd:]

	var newSys bytes.Buffer
	_ = binary.Write(&newSys, binary.LittleEndian, levelsLen)
	_ = binary.Write(&newSys, binary.LittleEndian, instrLen)
	_ = binary.Write(&newSys, binary.LittleEndian, uint64(len(newCalldata)))
	_ = binary.Write(&newSys, binary.LittleEndian, bodyLen)
	newSys.Write(sys[sysHdr:instrEnd])
	newSys.Write(newCalldata)
	newSys.Write(sys[calldataEnd:bodyEnd])

	var out bytes.Buffer
	_ = binary.Write(&out, binary.LittleEndian, uint64(newSys.Len()+len(coeffTable)))
	out.Write(versionBytes)
	out.Write(newSys.Bytes())
	out.Write(coeffTable)
	return out.Bytes()
}

func encodeCalldataPayload(values []uint32) []byte {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(values)))
	var tmp [binary.MaxVarintLen32]byte
	for _, v := range values {
		n := binary.PutUvarint(tmp[:], uint64(v))
		buf.Write(tmp[:n])
	}
	return buf.Bytes()
}

func TestCalldataDecoderSerialAndParallelParityAndRejection(t *testing.T) {
	solver.RegisterHint(decoderCube)
	compiled, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &decoderCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	if _, err := compiled.WriteTo(&encoded); err != nil {
		t.Fatal(err)
	}
	base := encoded.Bytes()

	// Build a >= 1 MiB calldata payload to trigger the parallel path (when GOMAXPROCS >= 2)
	// and verify serial (GOMAXPROCS=1) and parallel paths produce identical results.
	largeVals := make([]uint32, 450_000)
	for i := range largeVals {
		switch i % 5 {
		case 0:
			largeVals[i] = 0
		case 1:
			largeVals[i] = 127
		case 2:
			largeVals[i] = 128
		case 3:
			largeVals[i] = 1<<21 + uint32(i)
		default:
			largeVals[i] = ^uint32(0) - uint32(i)
		}
	}
	validLarge := encodeCalldataPayload(largeVals)
	if len(validLarge) < 1<<20 {
		t.Fatalf("expected >= 1 MiB calldata fixture, got %d bytes", len(validLarge))
	}
	largeStream := replaceCalldataSection(base, validLarge)

	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)

	csSerial := groth16.NewCS(ecc.BN254)
	if _, err := csSerial.ReadFrom(bytes.NewReader(largeStream)); err != nil {
		t.Fatalf("serial decode failed on valid large calldata: %v", err)
	}

	runtime.GOMAXPROCS(4)
	csParallel := groth16.NewCS(ecc.BN254)
	if _, err := csParallel.ReadFrom(bytes.NewReader(largeStream)); err != nil {
		t.Fatalf("parallel decode failed on valid large calldata: %v", err)
	}
	var serialOut, parallelOut bytes.Buffer
	if _, err := csSerial.WriteTo(&serialOut); err != nil {
		t.Fatal(err)
	}
	if _, err := csParallel.WriteTo(&parallelOut); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(serialOut.Bytes(), parallelOut.Bytes()) {
		t.Fatal("serial and parallel calldata decoding diverged")
	}

	// Malformed calldata fixtures that must be rejected in BOTH serial and parallel modes.
	truncatedVarint := append(append([]byte(nil), validLarge...), 0x80)
	trailingByte := append(append([]byte(nil), validLarge...), 0x01)
	// Append a 5-byte varint encoding 1<<32 (exceeds uint32).
	overflowPayload := make([]byte, 0, len(validLarge)+8)
	overflowPayload = binary.LittleEndian.AppendUint64(overflowPayload, uint64(len(largeVals)+1))
	overflowPayload = append(overflowPayload, validLarge[8:]...)
	overflowPayload = append(overflowPayload, 0x80, 0x80, 0x80, 0x80, 0x10)
	overlongVarint := make([]byte, 0, len(validLarge)+8)
	overlongVarint = binary.LittleEndian.AppendUint64(overlongVarint, uint64(len(largeVals)+1))
	overlongVarint = append(overlongVarint, validLarge[8:]...)
	overlongVarint = append(overlongVarint, 0x81, 0x80, 0x80, 0x80, 0x80, 0x00)
	inflatedCount := append([]byte(nil), validLarge...)
	binary.LittleEndian.PutUint64(inflatedCount[:8], uint64(len(largeVals)+1))
	smallTruncated := []byte{1, 0, 0, 0, 0, 0, 0, 0, 0x80}
	smallTrailing := []byte{1, 0, 0, 0, 0, 0, 0, 0, 0x05, 0x06}
	shortHeader := []byte{1, 2, 3}

	badCases := []struct {
		name     string
		calldata []byte
	}{
		{"short_header", shortHeader},
		{"small_truncated_varint", smallTruncated},
		{"small_trailing_byte", smallTrailing},
		{"large_truncated_varint", truncatedVarint},
		{"large_trailing_byte", trailingByte},
		{"large_u32_overflow", overflowPayload},
		{"large_overlong_varint", overlongVarint},
		{"large_inflated_count", inflatedCount},
	}

	for _, procs := range []int{1, 4} {
		runtime.GOMAXPROCS(procs)
		for _, tc := range badCases {
			stream := replaceCalldataSection(base, tc.calldata)
			cs := groth16.NewCS(ecc.BN254)
			if _, err := cs.ReadFrom(bytes.NewReader(stream)); err == nil {
				t.Fatalf("procs=%d case=%s: expected decode error, got nil", procs, tc.name)
			}
		}
	}

	// Truncated System header and wrapping uint64 section length must both fail cleanly.
	truncSys := append([]byte(nil), base[:40]...)
	binary.LittleEndian.PutUint64(truncSys[0:8], 8)
	if _, err := groth16.NewCS(ecc.BN254).ReadFrom(bytes.NewReader(truncSys)); err == nil {
		t.Fatal("expected error for truncated System header")
	}
	overflowHdr := append([]byte(nil), base...)
	binary.LittleEndian.PutUint64(overflowHdr[32+16:32+24], ^uint64(0))
	if _, err := groth16.NewCS(ecc.BN254).ReadFrom(bytes.NewReader(overflowHdr)); err == nil {
		t.Fatal("expected error for overflowing section length in System header")
	}
}
