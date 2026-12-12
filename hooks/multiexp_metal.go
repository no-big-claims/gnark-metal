//go:build darwin && arm64 && cgo && !noasm && !noadx

package bn254

/*
#cgo CFLAGS: -I${SRCDIR}/metal_msm
#cgo LDFLAGS: -L${SRCDIR}/metal_msm -lmetal_msm -framework Metal -framework Foundation
#include "metal_msm.h"
*/
import "C"
import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

var metalInitOnce sync.Once
var metalAvailable bool

// metalMsmThreshold is the enforced minimum point count routed to Metal GPU.
// Smaller calls stay on upstream CPU; actual CPU/Metal throughput crossover
// depends on the chip and batch size (see README benchmarks).
const metalMsmThreshold = 1 << 12 // 4096

// Bound the Metal working set per dispatch (~190 MiB peak GPU memory) so large
// Groth16 MSMs stay well within macOS Metal's command-buffer watchdog and
// unified-memory limits. Every batch runs on Metal; only the window and batch sums are
// combined on CPU.
const metalMsmMaxBatchPoints = C.METAL_MSM_MAX_BATCH_POINTS

func initMetal() {
	metalInitOnce.Do(func() {
		metalAvailable = (C.metal_msm_init() == 0)
	})
}

// metalMultiExpG1 runs MSM on Metal GPU.
// On little-endian ARM64, gnark-crypto's [4]uint64 Montgomery elements share
// the exact byte layout of Metal's [8]uint32 limbs, so Go passes slice pointers
// directly across CGo without CPU limb conversion; the native Objective-C
// bridge then copies points and scalars into Metal buffers.
func metalMultiExpG1(p *G1Jac, points []G1Affine, scalars []fr.Element) error {
	n := len(points)
	if n == 0 || len(scalars) != n {
		return fmt.Errorf("invalid Metal MSM inputs: points=%d scalars=%d", n, len(scalars))
	}

	pointsU32 := (*uint32)(unsafe.Pointer(&points[0]))
	scalarsU32 := (*uint32)(unsafe.Pointer(&scalars[0]))

	// Fail at compile time if gnark changes its raw Jacobian or Affine layout.
	const (
		jacWords = unsafe.Sizeof(G1Jac{}) / unsafe.Sizeof(uint32(0))
		affWords = unsafe.Sizeof(G1Affine{}) / unsafe.Sizeof(uint32(0))
	)
	var (
		_ [24]uint32 = [jacWords]uint32{}
		_ [16]uint32 = [affWords]uint32{}
		_ [0]byte    = [unsafe.Offsetof(G1Jac{}.X)]byte{}
		_ [32]byte   = [unsafe.Offsetof(G1Jac{}.Y)]byte{}
		_ [64]byte   = [unsafe.Offsetof(G1Jac{}.Z)]byte{}
		_ [0]byte    = [unsafe.Offsetof(G1Affine{}.X)]byte{}
		_ [32]byte   = [unsafe.Offsetof(G1Affine{}.Y)]byte{}
	)
	var windows [C.METAL_MSM_WINDOW_COUNT]G1Jac

	ret := C.metal_msm_windows(
		(*C.uint32_t)(unsafe.Pointer(pointsU32)),
		(*C.uint32_t)(unsafe.Pointer(scalarsU32)),
		C.size_t(n),
		(*C.uint32_t)(unsafe.Pointer(&windows[0])),
	)
	if ret != 0 {
		return fmt.Errorf("metal_msm_windows failed for n=%d", n)
	}

	var sum G1Jac
	for i := len(windows) - 1; i >= 0; i-- {
		if i != len(windows)-1 {
			for j := 0; j < C.METAL_MSM_WINDOW_BITS; j++ {
				sum.DoubleAssign()
			}
		}
		if !windows[i].Z.IsZero() {
			sum.AddAssign(&windows[i])
		}
	}

	var aff G1Affine
	aff.FromJacobian(&sum)
	if !aff.IsOnCurve() {
		return fmt.Errorf("Metal MSM produced off-curve result for n=%d", n)
	}
	if err := notifyMetalMSMCompleted(n, C.GoString(C.metal_msm_device_name())); err != nil {
		return err
	}
	*p = sum

	return nil
}

// metalMultiExpG1Required executes every eligible MSM on Metal and fails
// closed on any GPU error. It never delegates to gnark-crypto's CPU path.
func metalMultiExpG1Required(p *G1Jac, points []G1Affine, scalars []fr.Element) error {
	return metalMultiExpG1Batched(p, points, scalars, metalMsmMaxBatchPoints, metalMultiExpG1)
}

func metalMultiExpG1Batched(p *G1Jac, points []G1Affine, scalars []fr.Element, limit int, run func(*G1Jac, []G1Affine, []fr.Element) error) error {
	if len(points) != len(scalars) || limit < 1 {
		return fmt.Errorf("invalid Metal MSM batch inputs")
	}
	var total G1Jac
	for start := 0; start < len(points); start += limit {
		end := start + limit
		if end > len(points) {
			end = len(points)
		}
		var batch G1Jac
		if err := run(&batch, points[start:end], scalars[start:end]); err != nil {
			return fmt.Errorf("Metal MSM batch [%d:%d] of %d: %w", start, end, len(points), err)
		}
		total.AddAssign(&batch)
	}
	// Do not publish a partial result when a later batch fails.
	*p = total
	return nil
}

// metalMultiExpAvailable returns true if Metal MSM is initialized and ready.
func metalMultiExpAvailable() bool {
	initMetal()
	return metalAvailable
}
