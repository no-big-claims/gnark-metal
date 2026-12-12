// metal_msm.m — C API for Apple Metal BN254 G1 MSM (linked via CGo static library)

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "metal_msm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>

static id<MTLDevice>               g_device         = nil;
static id<MTLCommandQueue>         g_queue          = nil;
static id<MTLLibrary>              g_library        = nil;
static id<MTLComputePipelineState> g_decompose_pipe = nil;
static id<MTLComputePipelineState> g_count_pipe     = nil;
static id<MTLComputePipelineState> g_prefix_pipe    = nil;
static id<MTLComputePipelineState> g_scatter_pipe   = nil;
static id<MTLComputePipelineState> g_accum_pipe     = nil;
static id<MTLComputePipelineState> g_merge_pipe     = nil;
static id<MTLComputePipelineState> g_red_seg_pipe   = nil;
static id<MTLComputePipelineState> g_red_win_pipe   = nil;
static pthread_once_t              g_init_once      = PTHREAD_ONCE_INIT;
static pthread_mutex_t             g_msm_mutex      = PTHREAD_MUTEX_INITIALIZER;
static char                        *g_device_name;
static int                         g_init_status    = -1;
static mach_timebase_info_data_t   g_timebase       = {0, 0};

#define WINDOW_BITS       METAL_MSM_WINDOW_BITS
#define HALF_BUCKETS      ((1u << (WINDOW_BITS - 1u)) + 1u)
#define NUM_WINDOWS       METAL_MSM_WINDOW_COUNT
#define REDUCE_SEG_LEN        32u
#define NUM_REDUCE_SEGS       (((HALF_BUCKETS - 1u) + REDUCE_SEG_LEN - 1u) / REDUCE_SEG_LEN)
#define TARGET_CHUNK_SIZE     256u
#define MAX_CHUNKS_PER_BUCKET 2048u
#define MAX_CHUNKS_PER_CMD    32768u
#define FP_LIMBS          8u
#define G1AFF_LIMBS       (2u * FP_LIMBS)
#define G1JAC_LIMBS       (3u * FP_LIMBS)
// Both (tid << 1) | sign and w * n + tid must fit in 32-bit uint in Metal shaders.
#define MAX_MSM_POINTS    METAL_MSM_MAX_BATCH_POINTS
#define RELEASE_BUF(b)    do { if (b) { [(b) release]; (b) = nil; } } while (0)

typedef struct {
    uint32_t flat_bucket;
    uint32_t start;
    uint32_t end;
} ChunkTask;

// ============================================================
// Command encoding helpers
// ============================================================

static int finish_command(id<MTLCommandBuffer> cmd, const char* label) {
    [cmd commit];
    [cmd waitUntilCompleted];
    if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cmd error];
        fprintf(stderr, "[gnark-metal] %s command failed: status=%lu domain=%s code=%ld error=%s\n",
                label,
                (unsigned long)[cmd status],
                err ? [[err domain] UTF8String] : "none",
                err ? (long)[err code] : 0L,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    return 0;
}

static void encode1d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pipe,
    id<MTLBuffer> bufs[], int nb,
    const uint32_t scalars[], int ns,
    NSUInteger grid
) {
    [enc setComputePipelineState:pipe];
    for (int i = 0; i < nb; i++) [enc setBuffer:bufs[i] offset:0 atIndex:(NSUInteger)i];
    for (int i = 0; i < ns; i++) [enc setBytes:&scalars[i] length:sizeof(uint32_t) atIndex:(NSUInteger)(nb + i)];
    NSUInteger tg = [pipe maxTotalThreadsPerThreadgroup];
    if (tg > 256) tg = 256;
    if (tg > grid) tg = grid;
    if (tg == 0) tg = 1;
    [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void encode2d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pipe,
    id<MTLBuffer> bufs[], int nb,
    const uint32_t scalars[], int ns,
    NSUInteger gx, NSUInteger gy
) {
    [enc setComputePipelineState:pipe];
    for (int i = 0; i < nb; i++) [enc setBuffer:bufs[i] offset:0 atIndex:(NSUInteger)i];
    for (int i = 0; i < ns; i++) [enc setBytes:&scalars[i] length:sizeof(uint32_t) atIndex:(NSUInteger)(nb + i)];
    NSUInteger maxT = [pipe maxTotalThreadsPerThreadgroup];
    NSUInteger tx = 16;
    if (tx > gx) tx = gx;
    if (tx == 0) tx = 1;
    NSUInteger ty = maxT / tx;
    if (ty > gy) ty = gy;
    if (ty == 0) ty = 1;
    [enc dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
}

// ============================================================
// Init
// ============================================================

extern const unsigned char _metal_shader_lib[];
extern const size_t _metal_shader_lib_size;

static id<MTLComputePipelineState> make_pipeline(
    NSString* name,
    uint32_t expected_buffers,
    uint32_t expected_scalars
) {
    NSError* err = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[gnark-metal] missing Metal function: %s\n", [name UTF8String]);
        return nil;
    }
    MTLAutoreleasedComputePipelineReflection reflection = nil;
    MTLPipelineOption opts = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;
    id<MTLComputePipelineState> pipe = [g_device newComputePipelineStateWithFunction:fn
                                                                             options:opts
                                                                          reflection:&reflection
                                                                               error:&err];
    [fn release];
    if (!pipe) {
        fprintf(stderr, "[gnark-metal] pipeline creation failed for %s: %s\n",
                [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    uint32_t total = expected_buffers + expected_scalars;
    uint32_t expected_mask = (1u << total) - 1u;
    uint32_t seen_mask = 0;
    if (!reflection) {
        fprintf(stderr, "[gnark-metal] missing pipeline reflection for %s\n", [name UTF8String]);
        [pipe release];
        return nil;
    }
    for (id<MTLBinding> binding in reflection.bindings) {
        if (binding.type != MTLBindingTypeBuffer) {
            fprintf(stderr, "[gnark-metal] shader ABI mismatch for %s: unexpected non-buffer binding at index %lu\n",
                    [name UTF8String], (unsigned long)binding.index);
            [pipe release];
            return nil;
        }
        NSUInteger idx = binding.index;
        if (idx >= total || (seen_mask & (1u << idx)) != 0) {
            fprintf(stderr, "[gnark-metal] shader ABI mismatch for %s: unexpected buffer index %lu (expected 0..%u)\n",
                    [name UTF8String], (unsigned long)idx, total - 1u);
            [pipe release];
            return nil;
        }
        seen_mask |= (1u << idx);
        if (idx >= expected_buffers) {
            id<MTLBufferBinding> buf = (id<MTLBufferBinding>)binding;
            if (buf.bufferDataSize != sizeof(uint32_t) || buf.bufferDataType != MTLDataTypeUInt) {
                fprintf(stderr, "[gnark-metal] shader ABI mismatch for %s: scalar index %lu size=%lu type=%lu (expected uint32)\n",
                        [name UTF8String],
                        (unsigned long)idx,
                        (unsigned long)buf.bufferDataSize,
                        (unsigned long)buf.bufferDataType);
                [pipe release];
                return nil;
            }
        }
    }
    if (seen_mask != expected_mask) {
        fprintf(stderr, "[gnark-metal] shader ABI mismatch for %s: binding mask 0x%x != expected 0x%x\n",
                [name UTF8String], seen_mask, expected_mask);
        [pipe release];
        return nil;
    }
    return pipe;
}

static void do_init(void) {
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) { g_init_status = -1; return; }

        g_queue = [g_device newCommandQueue];
        if (!g_queue) { g_init_status = -1; return; }

        NSError* err = nil;
        dispatch_data_t data = dispatch_data_create(
            _metal_shader_lib, _metal_shader_lib_size,
            NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        g_library = [g_device newLibraryWithData:data error:&err];
        dispatch_release(data);
        if (!g_library) {
            fprintf(stderr, "[gnark-metal] failed to load embedded metallib: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            g_init_status = -1;
            return;
        }

        g_decompose_pipe = make_pipeline(@"scalar_decompose_signed", 3, 3);
        g_count_pipe     = make_pipeline(@"bucket_count", 2, 3);
        g_prefix_pipe    = make_pipeline(@"prefix_sum", 3, 2);
        g_scatter_pipe   = make_pipeline(@"scatter_points", 4, 3);
        g_accum_pipe     = make_pipeline(@"bucket_accumulate_chunks", 5, 4);
        g_merge_pipe     = make_pipeline(@"bucket_merge_chunks", 4, 2);
        g_red_seg_pipe   = make_pipeline(@"bucket_reduce_segments", 3, 3);
        g_red_win_pipe   = make_pipeline(@"bucket_reduce_windows", 3, 2);

        if (!g_decompose_pipe || !g_count_pipe || !g_prefix_pipe ||
            !g_scatter_pipe || !g_accum_pipe || !g_merge_pipe ||
            !g_red_seg_pipe || !g_red_win_pipe) {
            g_init_status = -1;
            return;
        }

        mach_timebase_info(&g_timebase);
        const char *name = [[g_device name] UTF8String];
        if (!name || !(g_device_name = strdup(name))) return;
        g_init_status = 0;
    }
}

int metal_msm_init(void) {
    pthread_once(&g_init_once, do_init);
    return g_init_status;
}

// ============================================================
// MSM
// ============================================================

int metal_msm_windows(
    const uint32_t* points,
    const uint32_t* scalars,
    size_t n,
    uint32_t* result
) {
    if (metal_msm_init() != 0 || !points || !scalars || !result || n == 0 || n > MAX_MSM_POINTS) {
        return -1;
    }
    pthread_mutex_lock(&g_msm_mutex);
    int status = -1;

    @autoreleasepool {
        const uint32_t n32 = (uint32_t)n;
        const uint32_t wb = WINDOW_BITS;
        const uint32_t nw = NUM_WINDOWS;
        const uint32_t hb = HALF_BUCKETS;
        const uint32_t nsegs = NUM_REDUCE_SEGS;
        const size_t total_buckets = (size_t)nw * hb;

        const size_t pts_b = n * G1AFF_LIMBS * 4;
        const size_t sca_b = n * FP_LIMBS * 4;
        const size_t win_b = (size_t)nw * n * 2;
        const size_t sgn_b = (size_t)nw * n;
        const size_t cnt_b = total_buckets * 4;
        const size_t srt_b = (size_t)nw * n * 4;
        const size_t mrg_b = total_buckets * G1JAC_LIMBS * 4;
        const size_t seg_b = (size_t)nw * nsegs * G1JAC_LIMBS * 4;
        const size_t res_b = (size_t)nw * G1JAC_LIMBS * 4;

        const char* debug_env = getenv("GNARK_METAL_DEBUG");
        const int debug_log = (debug_env && strcmp(debug_env, "1") == 0);
        const double to_ms = (double)g_timebase.numer / (double)g_timebase.denom / 1e6;
        uint64_t t_start = debug_log ? mach_absolute_time() : 0;

        id<MTLBuffer> pts = nil, sca = nil, win = nil, sgn = nil;
        id<MTLBuffer> cnt = nil, off = nil, szb = nil, wrb = nil;
        id<MTLBuffer> srt = nil, tsk = nil, coff = nil, ccnt = nil;
        id<MTLBuffer> chk = nil, mrg = nil, ssum = nil, swgt = nil, res = nil;

        // Phase 1 buffers: scalar decomposition, bucket counts, prefix sums.
        sca = [g_device newBufferWithBytes:scalars length:sca_b options:MTLResourceStorageModeShared];
        win = [g_device newBufferWithLength:win_b  options:MTLResourceStorageModePrivate];
        sgn = [g_device newBufferWithLength:sgn_b  options:MTLResourceStorageModePrivate];
        cnt = [g_device newBufferWithLength:cnt_b  options:MTLResourceStorageModePrivate];
        off = [g_device newBufferWithLength:cnt_b  options:MTLResourceStorageModePrivate];
        szb = [g_device newBufferWithLength:cnt_b  options:MTLResourceStorageModeShared];
        wrb = [g_device newBufferWithLength:cnt_b  options:MTLResourceStorageModePrivate];

        if (!sca || !win || !sgn || !cnt || !off || !szb || !wrb) {
            fprintf(stderr, "[gnark-metal] phase-1 buffer allocation failed for n=%zu\n", n);
            goto cleanup;
        }

        // Command buffer 1: zero counts -> K1 decompose -> K2 count -> K3 prefix_sum -> copy off->wrb
        {
            id<MTLCommandBuffer> cmd1 = [g_queue commandBuffer];
            if (!cmd1) {
                fprintf(stderr, "[gnark-metal] failed to create count command buffer\n");
                goto cleanup;
            }
            id<MTLBlitCommandEncoder> blit0 = [cmd1 blitCommandEncoder];
            if (!blit0) { goto cleanup; }
            [blit0 fillBuffer:cnt range:NSMakeRange(0, cnt_b) value:0];
            [blit0 endEncoding];

            id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
            if (!enc1) { goto cleanup; }
            {
                id<MTLBuffer> b[] = {sca, win, sgn};
                uint32_t s[] = {n32, wb, nw};
                encode1d(enc1, g_decompose_pipe, b, 3, s, 3, n);
            }
            {
                id<MTLBuffer> b[] = {win, cnt};
                uint32_t s[] = {n32, nw, hb};
                encode1d(enc1, g_count_pipe, b, 2, s, 3, n);
            }
            {
                id<MTLBuffer> b[] = {cnt, off, szb};
                uint32_t s[] = {nw, hb};
                encode1d(enc1, g_prefix_pipe, b, 3, s, 2, nw);
            }
            [enc1 endEncoding];

            id<MTLBlitCommandEncoder> blit1 = [cmd1 blitCommandEncoder];
            if (!blit1) { goto cleanup; }
            [blit1 copyFromBuffer:off sourceOffset:0 toBuffer:wrb destinationOffset:0 size:cnt_b];
            [blit1 endEncoding];

            if (finish_command(cmd1, "count_prefix") != 0) goto cleanup;
        }
        RELEASE_BUF(sca);
        RELEASE_BUF(cnt);

        // Plan adaptive chunks on CPU over the 53 KB bucket_sizes array (~5 us).
        coff = [g_device newBufferWithLength:cnt_b options:MTLResourceStorageModeShared];
        ccnt = [g_device newBufferWithLength:cnt_b options:MTLResourceStorageModeShared];
        if (!coff || !ccnt) {
            fprintf(stderr, "[gnark-metal] chunk metadata allocation failed\n");
            goto cleanup;
        }

        const uint32_t* sizes = (const uint32_t*)[szb contents];
        uint32_t* chunk_offsets = (uint32_t*)[coff contents];
        uint32_t* chunk_counts  = (uint32_t*)[ccnt contents];
        uint32_t total_chunks = 0;

        for (uint32_t w = 0; w < nw; w++) {
            chunk_offsets[w * hb] = total_chunks;
            chunk_counts[w * hb] = 0;
            for (uint32_t b = 1; b < hb; b++) {
                uint32_t flat = w * hb + b;
                uint32_t sz = sizes[flat];
                chunk_offsets[flat] = total_chunks;
                if (sz == 0) {
                    chunk_counts[flat] = 0;
                } else {
                    uint32_t nc = (sz + TARGET_CHUNK_SIZE - 1u) / TARGET_CHUNK_SIZE;
                    if (nc > MAX_CHUNKS_PER_BUCKET) nc = MAX_CHUNKS_PER_BUCKET;
                    chunk_counts[flat] = nc;
                    total_chunks += nc;
                }
            }
        }

        // All scalars are zero: result is the point at infinity.
        if (total_chunks == 0) {
            memset(result, 0, res_b);
            status = 0;
            goto cleanup;
        }

        const size_t tsk_b = (size_t)total_chunks * sizeof(ChunkTask);
        const size_t chk_b = (size_t)total_chunks * G1JAC_LIMBS * 4;
        tsk = [g_device newBufferWithLength:tsk_b options:MTLResourceStorageModeShared];
        if (!tsk) {
            fprintf(stderr, "[gnark-metal] task buffer allocation failed for chunks=%u\n", total_chunks);
            goto cleanup;
        }

        ChunkTask* tasks = (ChunkTask*)[tsk contents];
        uint32_t cursor = 0;
        for (uint32_t w = 0; w < nw; w++) {
            for (uint32_t b = 1; b < hb; b++) {
                uint32_t flat = w * hb + b;
                uint32_t nc = chunk_counts[flat];
                if (nc == 0) continue;
                uint32_t sz = sizes[flat];
                for (uint32_t c = 0; c < nc; c++) {
                    uint32_t start = (uint32_t)(((uint64_t)c * (uint64_t)sz) / (uint64_t)nc);
                    uint32_t end = (uint32_t)(((uint64_t)(c + 1u) * (uint64_t)sz) / (uint64_t)nc);
                    tasks[cursor++] = (ChunkTask){flat, start, end};
                }
            }
        }
        RELEASE_BUF(szb);

        // Phase 2: K4 scatter. Go bounds every batch to 2^20 points.
        srt = [g_device newBufferWithLength:srt_b options:MTLResourceStorageModePrivate];
        if (!srt) {
            fprintf(stderr, "[gnark-metal] scatter buffer allocation failed for n=%zu\n", n);
            goto cleanup;
        }
        {
            id<MTLCommandBuffer> cmd_scatter = [g_queue commandBuffer];
            if (!cmd_scatter) {
                fprintf(stderr, "[gnark-metal] failed to create scatter command buffer\n");
                goto cleanup;
            }
            id<MTLComputeCommandEncoder> enc_s = [cmd_scatter computeCommandEncoder];
            if (!enc_s) { goto cleanup; }
            id<MTLBuffer> b[] = {win, sgn, wrb, srt};
            uint32_t s[] = {n32, nw, hb};
            encode1d(enc_s, g_scatter_pipe, b, 4, s, 3, n);
            [enc_s endEncoding];
            if (finish_command(cmd_scatter, "scatter") != 0) goto cleanup;
        }
        RELEASE_BUF(win);
        RELEASE_BUF(sgn);
        RELEASE_BUF(wrb);

        // Phase 3: K5 bucket accumulation sliced into bounded command buffers.
        pts = [g_device newBufferWithBytes:points length:pts_b options:MTLResourceStorageModeShared];
        chk = [g_device newBufferWithLength:chk_b options:MTLResourceStorageModePrivate];
        if (!pts || !chk) {
            fprintf(stderr, "[gnark-metal] accumulate buffer allocation failed for n=%zu chunks=%u\n",
                    n, total_chunks);
            goto cleanup;
        }
        for (uint32_t task_offset = 0; task_offset < total_chunks; task_offset += MAX_CHUNKS_PER_CMD) {
            uint32_t task_count = total_chunks - task_offset;
            if (task_count > MAX_CHUNKS_PER_CMD) task_count = MAX_CHUNKS_PER_CMD;
            id<MTLCommandBuffer> cmd_acc = [g_queue commandBuffer];
            if (!cmd_acc) {
                fprintf(stderr, "[gnark-metal] failed to create accumulate command buffer\n");
                goto cleanup;
            }
            id<MTLComputeCommandEncoder> enc_a = [cmd_acc computeCommandEncoder];
            if (!enc_a) { goto cleanup; }
            id<MTLBuffer> b[] = {pts, srt, off, tsk, chk};
            uint32_t s[] = {n32, hb, task_offset, task_count};
            encode1d(enc_a, g_accum_pipe, b, 5, s, 4, task_count);
            [enc_a endEncoding];
            if (finish_command(cmd_acc, "accumulate") != 0) goto cleanup;
        }
        RELEASE_BUF(pts);
        RELEASE_BUF(srt);
        RELEASE_BUF(off);
        RELEASE_BUF(tsk);

        // Phase 4: K6 merge -> K7 segmented reduce -> K8 window reduce.
        mrg  = [g_device newBufferWithLength:mrg_b options:MTLResourceStorageModePrivate];
        ssum = [g_device newBufferWithLength:seg_b options:MTLResourceStorageModePrivate];
        swgt = [g_device newBufferWithLength:seg_b options:MTLResourceStorageModePrivate];
        res  = [g_device newBufferWithLength:res_b options:MTLResourceStorageModeShared];
        if (!mrg || !ssum || !swgt || !res) {
            fprintf(stderr, "[gnark-metal] reduce buffer allocation failed\n");
            goto cleanup;
        }
        {
            id<MTLCommandBuffer> cmd_red = [g_queue commandBuffer];
            if (!cmd_red) {
                fprintf(stderr, "[gnark-metal] failed to create reduce command buffer\n");
                goto cleanup;
            }
            id<MTLComputeCommandEncoder> enc_r = [cmd_red computeCommandEncoder];
            if (!enc_r) { goto cleanup; }
            {
                id<MTLBuffer> b[] = {chk, coff, ccnt, mrg};
                uint32_t s[] = {nw, hb};
                encode2d(enc_r, g_merge_pipe, b, 4, s, 2, nw, hb);
            }
            {
                id<MTLBuffer> b[] = {mrg, ssum, swgt};
                uint32_t s[] = {nw, hb, nsegs};
                encode2d(enc_r, g_red_seg_pipe, b, 3, s, 3, nw, nsegs);
            }
            {
                id<MTLBuffer> b[] = {ssum, swgt, res};
                uint32_t s[] = {nw, nsegs};
                encode1d(enc_r, g_red_win_pipe, b, 3, s, 2, nw);
            }
            [enc_r endEncoding];

            if (finish_command(cmd_red, "reduce") != 0) goto cleanup;
        }

        memcpy(result, [res contents], res_b);

        if (debug_log) {
            uint64_t t_end = mach_absolute_time();
            fprintf(stderr, "[gnark-metal] n=%zu chunks=%u total=%.2fms\n",
                    n, total_chunks, (t_end - t_start) * to_ms);
        }

        status = 0;

    cleanup:
        RELEASE_BUF(pts); RELEASE_BUF(sca); RELEASE_BUF(win); RELEASE_BUF(sgn);
        RELEASE_BUF(cnt); RELEASE_BUF(off); RELEASE_BUF(szb); RELEASE_BUF(wrb);
        RELEASE_BUF(srt); RELEASE_BUF(tsk); RELEASE_BUF(coff); RELEASE_BUF(ccnt);
        RELEASE_BUF(chk); RELEASE_BUF(mrg); RELEASE_BUF(ssum); RELEASE_BUF(swgt);
        RELEASE_BUF(res);
    }

    pthread_mutex_unlock(&g_msm_mutex);
    return status;
}

const char* metal_msm_device_name(void) {
    return metal_msm_init() == 0 ? g_device_name : "not initialized";
}
