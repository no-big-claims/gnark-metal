// BN254 G1 MSM kernels — Pippenger bucket method with fixed-window signed-digit
// recoding, adaptive chunked bucket accumulation, and segmented reduction.
//
// Pipeline:
//   K1: scalar_decompose_signed  — extract signed c-bit windows with carry propagation
//   K2: bucket_count             — count points per (window, |bucket|) pair
//   K3: prefix_sum               — exclusive prefix sum per window
//   K4: scatter_points           — scatter (point_index << 1 | sign) into bucket ranges
//   K5: bucket_accumulate_chunks — accumulate only non-empty adaptive bucket chunks
//   K6: bucket_merge_chunks      — merge each bucket's active chunks
//   K7: bucket_reduce_segments   — parallel running sum over 32-bucket segments
//   K8: bucket_reduce_windows    — combine segments into one Jacobian result per window

#include "bn254.h"

struct ChunkTask {
    uint flat_bucket; // w * half_buckets + b
    uint start;       // inclusive offset within bucket
    uint end;         // exclusive offset within bucket
};

constant uint REDUCE_SEG_LEN = 32u;

// ----------------------------------------------------------
// K1: Fixed-window signed-digit scalar recoding
// Window value v in [0, 2^c): if v >= 2^(c-1), store (2^c - v) with sign=1
// and carry +1 to the next window. Output bucket values lie in [0, 2^(c-1)].
// ----------------------------------------------------------
kernel void scalar_decompose_signed(
    device const uint* scalars     [[buffer(0)]],
    device ushort*     windows     [[buffer(1)]],
    device uchar*      signs       [[buffer(2)]],
    constant uint&     n           [[buffer(3)]],
    constant uint&     window_bits [[buffer(4)]],
    constant uint&     num_windows [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;

    uint mask = (1u << window_bits) - 1u;
    uint half_val = 1u << (window_bits - 1);
    uint full = 1u << window_bits;

    Fr scalar_mont;
    for (uint i = 0; i < 8; i++) {
        scalar_mont.limbs[i] = scalars[tid * 8 + i];
    }
    Fr scalar = fr_from_mont(scalar_mont);
    uint s[9];
    for (uint i = 0; i < 8; i++) {
        s[i] = scalar.limbs[i];
    }
    s[8] = 0;

    for (uint w = 0; w < num_windows; w++) {
        uint bit_offset = w * window_bits;
        uint limb_idx = bit_offset / 32;
        uint bit_in_limb = bit_offset % 32;

        uint val = 0;
        if (limb_idx < 9) {
            val = s[limb_idx] >> bit_in_limb;
            if (bit_in_limb + window_bits > 32 && limb_idx + 1 < 9) {
                val |= s[limb_idx + 1] << (32 - bit_in_limb);
            }
        }
        val &= mask;

        if (val == 0) {
            windows[w * n + tid] = 0;
            signs[w * n + tid] = 0;
        } else if (val < half_val) {
            windows[w * n + tid] = ushort(val);
            signs[w * n + tid] = 0;
        } else {
            windows[w * n + tid] = ushort(full - val);
            signs[w * n + tid] = 1;

            uint carry_bit = bit_offset + window_bits;
            uint carry_limb = carry_bit / 32;
            uint carry_shift = carry_bit % 32;
            if (carry_limb < 9) {
                uint add = 1u << carry_shift;
                for (uint k = carry_limb; k < 9; k++) {
                    uint prev = s[k];
                    s[k] = prev + add;
                    if (s[k] >= prev) break;
                    add = 1u;
                }
            }
        }
    }
}

// ----------------------------------------------------------
// K2: Count points per bucket per window (half_buckets = 2^(c-1) + 1)
// ----------------------------------------------------------
kernel void bucket_count(
    device const ushort* windows     [[buffer(0)]],
    device atomic_uint*  counts      [[buffer(1)]],
    constant uint&       n           [[buffer(2)]],
    constant uint&       num_windows [[buffer(3)]],
    constant uint&       half_buckets[[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;

    for (uint w = 0; w < num_windows; w++) {
        uint bucket = uint(windows[w * n + tid]);
        if (bucket > 0) {
            atomic_fetch_add_explicit(&counts[w * half_buckets + bucket],
                                      1u, memory_order_relaxed);
        }
    }
}

// ----------------------------------------------------------
// K3: Exclusive prefix sum per window
// ----------------------------------------------------------
kernel void prefix_sum(
    device const uint* counts       [[buffer(0)]],
    device uint*       offsets      [[buffer(1)]],
    device uint*       bucket_sizes [[buffer(2)]],
    constant uint&     num_windows  [[buffer(3)]],
    constant uint&     half_buckets [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_windows) return;

    uint w = tid;
    uint running = 0;
    for (uint b = 0; b < half_buckets; b++) {
        uint c = counts[w * half_buckets + b];
        offsets[w * half_buckets + b] = running;
        bucket_sizes[w * half_buckets + b] = c;
        running += c;
    }
}

// ----------------------------------------------------------
// K4: Scatter packed (point_index << 1 | sign) entries into bucket order
// ----------------------------------------------------------
kernel void scatter_points(
    device const ushort* windows        [[buffer(0)]],
    device const uchar*  signs          [[buffer(1)]],
    device atomic_uint*  write_offsets  [[buffer(2)]],
    device uint*         sorted_entries [[buffer(3)]],
    constant uint&       n              [[buffer(4)]],
    constant uint&       num_windows    [[buffer(5)]],
    constant uint&       half_buckets   [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;

    for (uint w = 0; w < num_windows; w++) {
        uint bucket = uint(windows[w * n + tid]);
        if (bucket > 0) {
            uint pos = atomic_fetch_add_explicit(&write_offsets[w * half_buckets + bucket],
                                                 1u, memory_order_relaxed);
            uint sign = uint(signs[w * n + tid]);
            sorted_entries[w * n + pos] = (tid << 1) | sign;
        }
    }
}

// ----------------------------------------------------------
// K5: Adaptive chunked bucket accumulation (1D grid of slice task_count)
// Each task covers a bounded slice [start, end) of one non-empty bucket,
// and the host slices total_chunks across short command buffers so skewed or
// large MSMs stay well below macOS Metal's command watchdog.
// ----------------------------------------------------------
kernel void bucket_accumulate_chunks(
    device const G1Affine*  points         [[buffer(0)]],
    device const uint*      sorted_entries [[buffer(1)]],
    device const uint*      offsets        [[buffer(2)]],
    device const ChunkTask* tasks          [[buffer(3)]],
    device G1Jacobian*      chunk_buckets  [[buffer(4)]],
    constant uint&          n              [[buffer(5)]],
    constant uint&          half_buckets   [[buffer(6)]],
    constant uint&          task_offset    [[buffer(7)]],
    constant uint&          task_count     [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= task_count) return;

    uint task_idx = task_offset + tid;
    ChunkTask task = tasks[task_idx];
    uint w = task.flat_bucket / half_buckets;
    uint base_off = offsets[task.flat_bucket];

    G1Jacobian acc = g1_identity();
    for (uint i = task.start; i < task.end; i++) {
        uint entry = sorted_entries[w * n + base_off + i];
        uint pt_idx = entry >> 1;
        uint is_neg = entry & 1u;

        G1Affine pt = points[pt_idx];
        if (is_neg) {
            pt.y = fp_neg(pt.y);
        }
        acc = g1_add_mixed(acc, pt);
    }

    chunk_buckets[task_idx] = acc;
}

// ----------------------------------------------------------
// K6: Merge active chunks into one Jacobian point per bucket
// ----------------------------------------------------------
kernel void bucket_merge_chunks(
    device const G1Jacobian* chunk_buckets  [[buffer(0)]],
    device const uint*       chunk_offsets  [[buffer(1)]],
    device const uint*       chunk_counts   [[buffer(2)]],
    device G1Jacobian*       merged_buckets [[buffer(3)]],
    constant uint&           num_windows    [[buffer(4)]],
    constant uint&           half_buckets   [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint w = tid.x;
    uint b = tid.y;
    if (w >= num_windows || b >= half_buckets) return;

    uint flat = w * half_buckets + b;
    uint count = chunk_counts[flat];
    if (b == 0 || count == 0) {
        merged_buckets[flat] = g1_identity();
        return;
    }

    uint base = chunk_offsets[flat];
    G1Jacobian acc = chunk_buckets[base];
    for (uint c = 1; c < count; c++) {
        acc = g1_add(acc, chunk_buckets[base + c]);
    }
    merged_buckets[flat] = acc;
}

// ----------------------------------------------------------
// K7: Segmented bucket reduction — each thread reduces up to 32 buckets.
// Segment s covers buckets base+1 .. base+count where base = s * 32, producing:
//   seg_sums[w, s]     = sum_{j=1..count} B_{base+j}
//   seg_weighted[w, s] = sum_{j=1..count} j * B_{base+j}
// ----------------------------------------------------------
kernel void bucket_reduce_segments(
    device const G1Jacobian* merged_buckets [[buffer(0)]],
    device G1Jacobian*       seg_sums       [[buffer(1)]],
    device G1Jacobian*       seg_weighted   [[buffer(2)]],
    constant uint&           num_windows    [[buffer(3)]],
    constant uint&           half_buckets   [[buffer(4)]],
    constant uint&           num_segs       [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint w = tid.x;
    uint s = tid.y;
    if (w >= num_windows || s >= num_segs) return;

    uint max_bucket = half_buckets - 1u;
    uint base = s * REDUCE_SEG_LEN;
    uint count = (base < max_bucket) ? min(REDUCE_SEG_LEN, max_bucket - base) : 0u;

    G1Jacobian running_sum = g1_identity();
    G1Jacobian weighted = g1_identity();
    for (int j = int(count); j >= 1; j--) {
        running_sum = g1_add(running_sum, merged_buckets[w * half_buckets + base + uint(j)]);
        weighted = g1_add(weighted, running_sum);
    }

    uint out_idx = w * num_segs + s;
    seg_sums[out_idx] = running_sum;
    seg_weighted[out_idx] = weighted;
}

// ----------------------------------------------------------
// K8: Combine segment results per window:
//   sum_{b=1..M} b * B_b = sum_s W_s + 32 * sum_{s>=1} s * R_s
// ----------------------------------------------------------
kernel void bucket_reduce_windows(
    device const G1Jacobian* seg_sums       [[buffer(0)]],
    device const G1Jacobian* seg_weighted   [[buffer(1)]],
    device G1Jacobian*       window_results [[buffer(2)]],
    constant uint&           num_windows    [[buffer(3)]],
    constant uint&           num_segs       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_windows) return;

    uint w = tid;
    uint base = w * num_segs;

    G1Jacobian sum_w = g1_identity();
    for (uint s = 0; s < num_segs; s++) {
        sum_w = g1_add(sum_w, seg_weighted[base + s]);
    }

    G1Jacobian run_r = g1_identity();
    G1Jacobian weighted_r = g1_identity();
    for (int s = int(num_segs) - 1; s >= 1; s--) {
        run_r = g1_add(run_r, seg_sums[base + uint(s)]);
        weighted_r = g1_add(weighted_r, run_r);
    }
    // Multiply weighted_r by REDUCE_SEG_LEN (32 = 2^5)
    for (uint d = 0; d < 5; d++) {
        weighted_r = g1_double(weighted_r);
    }

    window_results[w] = g1_add(sum_w, weighted_r);
}
