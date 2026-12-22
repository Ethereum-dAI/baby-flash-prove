// Goldilocks field, its quadratic extension (w^2 = 7) and BLAKE3 for short inputs, for the
// kernels in prover.cu. Values are canonical, as in src/field.rs.
#pragma once
#include <cstdint>
#define P 0xffffffff00000001ULL
#define EPS 0xffffffffULL
#define HD __host__ __device__ __forceinline__
typedef uint64_t u64;
typedef uint32_t u32;

HD u64 gl_reduce(u64 lo, u64 hi) {
    u64 hh = hi >> 32, hl = hi & EPS;
    u64 t0 = lo - hh;
    if (lo < hh) t0 -= EPS;
    u64 t1 = (hl << 32) - hl;
    u64 r = t0 + t1;
    if (r < t0) r += EPS;
    if (r >= P) r -= P;
    return r;
}
HD u64 mulhi(u64 a, u64 b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (u64)(((unsigned __int128)a * b) >> 64);
#endif
}
HD u64 fmul(u64 a, u64 b) { return gl_reduce(a * b, mulhi(a, b)); }
HD u64 fadd(u64 a, u64 b) {
    u64 s = a + b;
    if (s < a || s >= P) s -= P;
    return s;
}
HD u64 fsub(u64 a, u64 b) { return a >= b ? a - b : a + P - b; }

struct alignas(16) E { u64 a, b; };
HD E eadd(E x, E y) { return {fadd(x.a, y.a), fadd(x.b, y.b)}; }
HD E esub(E x, E y) { return {fsub(x.a, y.a), fsub(x.b, y.b)}; }
HD E emul(E x, E y) {
    u64 a = fmul(x.a, y.a), b = fmul(x.b, y.b);
    u64 c = fmul(fadd(x.a, x.b), fadd(y.a, y.b));
    return {fadd(a, fmul(7, b)), fsub(fsub(c, a), b)};
}
HD E emulf(E x, u64 s) { return {fmul(x.a, s), fmul(x.b, s)}; }

static const __device__ u32 B3IV[8] = {0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19};
__device__ __forceinline__ u32 rotr(u32 x, int n) { return __funnelshift_r(x, x, n); }
#define G(a, b, c, d, x, y) \
    a += b + (x); d = rotr(d ^ a, 16); c += d; b = rotr(b ^ c, 12); \
    a += b + (y); d = rotr(d ^ a, 8); c += d; b = rotr(b ^ c, 7);
// cv <- compress(cv, m) for a block of `len` bytes of chunk 0
__device__ __forceinline__ void b3_compress(u32* cv, u32* m, u32 flags, u32 len = 64) {
    u32 v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
    u32 v8 = B3IV[0], v9 = B3IV[1], v10 = B3IV[2], v11 = B3IV[3], v12 = 0, v13 = 0, v14 = len, v15 = flags;
    for (int r = 0;; r++) {
        G(v0, v4, v8, v12, m[0], m[1]) G(v1, v5, v9, v13, m[2], m[3]) G(v2, v6, v10, v14, m[4], m[5]) G(v3, v7, v11, v15, m[6], m[7])
        G(v0, v5, v10, v15, m[8], m[9]) G(v1, v6, v11, v12, m[10], m[11]) G(v2, v7, v8, v13, m[12], m[13]) G(v3, v4, v9, v14, m[14], m[15])
        if (r == 6) break;
        u32 t[16] = {m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13], m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]};
        for (int i = 0; i < 16; i++) m[i] = t[i];
    }
    cv[0] = v0 ^ v8; cv[1] = v1 ^ v9; cv[2] = v2 ^ v10; cv[3] = v3 ^ v11;
    cv[4] = v4 ^ v12; cv[5] = v5 ^ v13; cv[6] = v6 ^ v14; cv[7] = v7 ^ v15;
}
