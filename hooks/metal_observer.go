package bn254

import "sync"

// MetalMSMCompletion describes one completed Metal G1 MSM batch after
// curve-membership validation.
type MetalMSMCompletion struct {
	Points int
	Device string
}

// MetalMSMObserver receives each completed Metal G1 MSM batch. Observers may be
// invoked concurrently from multiple goroutines. Returning a non-nil error
// aborts the MSM call before the result is published.
type MetalMSMObserver func(MetalMSMCompletion) error

var (
	metalMSMObserverMu sync.RWMutex
	metalMSMObserver   MetalMSMObserver
)

// SetMetalMSMObserver installs or clears the process-wide observer called after
// each completed Metal G1 MSM batch. Passing nil disables observation.
func SetMetalMSMObserver(fn MetalMSMObserver) {
	metalMSMObserverMu.Lock()
	metalMSMObserver = fn
	metalMSMObserverMu.Unlock()
}

func notifyMetalMSMCompleted(points int, device string) error {
	metalMSMObserverMu.RLock()
	fn := metalMSMObserver
	metalMSMObserverMu.RUnlock()
	if fn == nil {
		return nil
	}
	return fn(MetalMSMCompletion{Points: points, Device: device})
}
