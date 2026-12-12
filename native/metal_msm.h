#ifndef METAL_MSM_H
#define METAL_MSM_H

#include <stdint.h>
#include <stddef.h>

// Initialize Metal GPU MSM (also called automatically by metal_msm_windows).
// Returns 0 on success, -1 on failure.
int metal_msm_init(void);

#define METAL_MSM_MAX_BATCH_POINTS (1u << 20)
#define METAL_MSM_WINDOW_BITS 10u
#define METAL_MSM_WINDOW_COUNT ((256u + METAL_MSM_WINDOW_BITS - 1u) / METAL_MSM_WINDOW_BITS)

// Return the signed bucket sum for each window, least significant first.
//
// points:  N × 16 uint32 — G1Affine points (X, Y) in Montgomery form [8]u32 each
// scalars: N × 8 uint32  — scalar-field elements in Montgomery form
// n:       number of point-scalar pairs
// result:  METAL_MSM_WINDOW_COUNT × 24 uint32 — G1Jacobian (X, Y, Z) in Montgomery form [8]u32 each
//
// Returns 0 on success, -1 on error.
int metal_msm_windows(
    const uint32_t* points,
    const uint32_t* scalars,
    size_t n,
    uint32_t* result
);

// Get the Metal GPU device name (for logging).
const char* metal_msm_device_name(void);

#endif // METAL_MSM_H
