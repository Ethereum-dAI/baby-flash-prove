// GPU prover primitives. Every function computes what its CPU counterpart in src/ computes, so
// proofs are byte-identical; src/gpu.rs wraps them. Functions return 0 on success.
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "gl.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cuda: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)
#define T 256
#define GRID(n) (((n) + T - 1) / T), T
#define ID ((u64)blockIdx.x * T + threadIdx.x)

// ------------------------------------------------------------------ memory

extern "C" int g_init(u64* free_bytes) {
    cudaMemPool_t pool;
    CK(cudaDeviceGetDefaultMemPool(&pool, 0));
    u64 keep = ~0ULL;
    CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
    size_t f, t;
    CK(cudaMemGetInfo(&f, &t));
    *free_bytes = f;
    return 0;
}
extern "C" int g_alloc(void** p, u64 bytes) { CK(cudaMallocAsync(p, bytes ? bytes : 16, 0)); return 0; }
extern "C" int g_free(void* p) { CK(cudaFreeAsync(p, 0)); return 0; }
extern "C" int g_zero(void* p, u64 bytes) { CK(cudaMemsetAsync(p, 0, bytes)); return 0; }
extern "C" int g_get(void* h, const void* d, u64 bytes) { CK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost)); return 0; }
extern "C" int g_put(void* d, const void* h, u64 bytes) { CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); return 0; }
extern "C" int g_sync() { CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); return 0; }

// small arrays passed to kernels: a ring in device memory, written in stream order
// per host thread: GPU calls may come from several threads at once
static thread_local char* ring = nullptr;
static thread_local u64 ring_at = 0;
static const u64 RING = 64ULL << 20;
static void* scratch(const void* h, u64 bytes) {
    if (!ring && cudaMalloc((void**)&ring, RING) != cudaSuccess) return nullptr;
    u64 b = (bytes + 63) & ~63ULL;
    if (b > RING) return nullptr;
    if (ring_at + b > RING) { cudaDeviceSynchronize(); ring_at = 0; }
    void* p = ring + ring_at;
    ring_at += b;
    if (cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return p;
}

// make room for a group of scratch() calls whose results are used together
static void ring_need(u64 bytes) { if (ring_at + bytes > RING) { cudaDeviceSynchronize(); ring_at = 0; } }

// ------------------------------------------------------------------ sums: NB blocks, each
// accumulating per thread and reducing in shared memory; the host adds the block results

#define NB 1024
#define MAXK 6
static thread_local E* d_sum = nullptr;
static thread_local E* h_sum = nullptr;
static int sum_init() {
    if (!d_sum) { CK(cudaMalloc(&d_sum, NB * MAXK * sizeof(E))); CK(cudaMallocHost(&h_sum, NB * MAXK * sizeof(E))); }
    return 0;
}
static int sum_out(int k, E* out) {
    CK(cudaMemcpy(h_sum, d_sum, NB * k * sizeof(E), cudaMemcpyDeviceToHost));
    for (int j = 0; j < k; j++) {
        E s = {0, 0};
        for (int b = 0; b < NB; b++) s = eadd(s, h_sum[b * k + j]);
        out[j] = s;
    }
    return 0;
}
__device__ __forceinline__ void block_sum(E* acc, int k, E* out) {
    __shared__ E sh[T];
    for (int j = 0; j < k; j++) {
        sh[threadIdx.x] = acc[j];
        __syncthreads();
        for (int h = T / 2; h; h >>= 1) {
            if (threadIdx.x < h) sh[threadIdx.x] = eadd(sh[threadIdx.x], sh[threadIdx.x + h]);
            __syncthreads();
        }
        if (threadIdx.x == 0) out[blockIdx.x * k + j] = sh[0];
        __syncthreads();
    }
}
// thread's index range over n items: i = ID, ID + NB * T, ...
#define EACH(i, n) for (u64 i = ID; i < (n); i += (u64)NB * T)

// ------------------------------------------------------------------ NTT

// w^k for the 2^lbits-th root from two tables: lo[k & 65535] hi[k >> 16]
__device__ __forceinline__ u64 twid(const u64* lo, const u64* hi, u64 k) {
    u64 l = lo[k & 65535];
    return k >> 16 ? fmul(l, hi[k >> 16]) : l;
}
// stages s0+1 .. s0+m of every row at once: 2^m values per group, 2^(10-m)... groups per block
#define LG 10
// The first pass (s0 = 0) reads the coefficients from `in` in bit-reversed order, zero above
// 2^cbits; later passes work in place. `list` (if not null) names the blocks to transform.
__global__ void k_pass(const u64* in, int stride_in, int cbits, const u64* list, u64 nlist, u64* a, const u64* lo, const u64* hi, const u64* small, u64 total, int lbits, int s0, int m) {
    __shared__ u64 sh[1 << LG];
    // a block handles 2^(LG-m) neighbouring groups of 2^m values with stride 2^s0
    int gb = LG - m;
    u64 blk = blockIdx.x;
    if (list) { if (blk >= nlist) return; blk = list[blk]; }
    if ((blk << LG) >= total) return;
    u64 stride = 1ULL << s0;
    #define ADDR(g, k) ({ u64 gi = (blk << gb) + (g); u64 low = gi & (stride - 1); ((gi >> s0) << (s0 + m)) + low + ((u64)(k) << s0); })
    int per = (1 << LG) / T;
    for (int j = 0; j < per; j++) {
        int x = threadIdx.x + j * T, g = x >> m, k = x & ((1 << m) - 1);
        u64 at = ADDR(g, k);
        if (in) {
            u64 r = at >> lbits, t = __brevll(at & ((1ULL << lbits) - 1)) >> (64 - lbits);
            sh[x] = t >> cbits ? 0 : in[((r << cbits) + t) * stride_in];
        } else {
            // value k of the group sits at bit-reversed frequency: its twiddle is
            // w^(low rev_m(k)) for the 2^(s0+m)-th root
            u64 low = at & (stride - 1), rk = __brev(k) >> (32 - m);
            u64 e = low * rk;
            sh[x] = e ? fmul(a[at], twid(lo, hi, e << (lbits - s0 - m))) : a[at];
        }
    }
    __syncthreads();
    for (int s = 1; s <= m; s++) {
        for (int j = 0; j < per / 2; j++) {
            int x = threadIdx.x + j * T;           // butterfly index in the block
            int g = x >> (m - 1), b = x & ((1 << (m - 1)) - 1);
            int half = 1 << (s - 1), k = b & (half - 1), base = ((b >> (s - 1)) << s) + k;
            u64* p = sh + (g << m) + base;
            u64 u = p[0], v = p[half];
            if (k) v = fmul(small[k << (LG - s)], v);
            p[0] = fadd(u, v);
            p[half] = fsub(u, v);
        }
        __syncthreads();
    }
    for (int j = 0; j < per; j++) {
        int x = threadIdx.x + j * T, g = x >> m, k = x & ((1 << m) - 1);
        a[ADDR(g, k)] = sh[x];
    }
}
static u64 fpow(u64 b, u64 e) { u64 r = 1; for (; e; e >>= 1, b = fmul(b, b)) if (e & 1) r = fmul(r, b); return r; }

// rows of 2^cbits coefficients (every `stride`-th value of `in`) -> rows of 2^lbits evaluations,
// natural order; out has room for nrows 2^lbits values
static int encode(const u64* in, int stride, u64 nrows, int cbits, int lbits, u64* out, const u64* want, u64 nwant) {
    u64 root = fpow(fpow(7, (P - 1) >> 32), 1ULL << (32 - lbits));
    std::vector<u64> tb((2 << 16) + (1 << (LG - 1)));  // lo, hi, then powers of the 2^LG-th root
    u64 x = 1, h = fpow(root, 65536), y = 1;
    for (int i = 0; i < 65536; i++) { tb[i] = x; x = fmul(x, root); tb[65536 + i] = y; y = fmul(y, h); }
    u64 sr = fpow(fpow(7, (P - 1) >> 32), 1ULL << (32 - LG)), z = 1;
    for (int i = 0; i < 1 << (LG - 1); i++) { tb[(2 << 16) + i] = z; z = fmul(z, sr); }
    ring_need(tb.size() * 8 + (64 << 10));
    u64* tw = (u64*)scratch(tb.data(), tb.size() * 8);
    if (!tw) return 1;
    u64 total = nrows << lbits;
    if (total < (1 << LG)) return fprintf(stderr, "g_encode: too small\n"), 1;
    for (int s0 = 0; s0 < lbits;) {
        int m = lbits - s0 < LG ? lbits - s0 : LG;
        // wanted position p needs, after stages .. s0 + m, the values at p mod 2^(s0 + m) of every
        // group: the last pass touches one group per row and position, earlier passes more
        const u64* list = nullptr;
        u64 nl = 0;
        if (want && s0 + m == lbits) {
            std::vector<u64> l;
            for (u64 r = 0; r < nrows; r++)
                for (u64 i = 0; i < nwant; i++) l.push_back(((r << (lbits - m)) + (want[i] & ((1ULL << s0) - 1))) >> (LG - m));
            std::sort(l.begin(), l.end());
            l.erase(std::unique(l.begin(), l.end()), l.end());
            nl = l.size();
            list = (const u64*)scratch(l.data(), nl * 8);
            if (!list) return 1;
        }
        k_pass<<<list ? nl : total >> LG, T>>>(s0 ? nullptr : in, stride, cbits, list, nl, out, tw, tw + 65536, tw + (2 << 16), total, lbits, s0, m);
        s0 += m;
    }
    CK(cudaGetLastError());
    return 0;
}

extern "C" int g_encode(const u64* in, int stride, u64 nrows, int cbits, int lbits, u64* out) { return encode(in, stride, nrows, cbits, lbits, out, nullptr, 0); }
// as g_encode, but only the values at positions `want` of each row are complete
extern "C" int g_encode_at(const u64* in, int stride, u64 nrows, int cbits, int lbits, u64* out, const u64* want, u64 nwant) { return encode(in, stride, nrows, cbits, lbits, out, want, nwant); }

// ------------------------------------------------------------------ Merkle

// leaf t: words (t + s nl) for s < 2^a, each `width` u64 read by get(); 8 u64 per block
__global__ void k_leaves_rows(const u64* cw, int rbits, int lbits, int a, u32* out, u64 nl) {
    u64 t = ID;
    if (t >= nl) return;
    int R = 1 << rbits, words = R << a;
    u32 cv[8];
    for (int i = 0; i < 8; i++) cv[i] = B3IV[i];
    for (int w0 = 0; w0 < words; w0 += 8) {
        u32 m[16];
        for (int i = 0; i < 8; i++) {
            int w = w0 + i;
            u64 v = cw[((u64)(w & (R - 1)) << lbits) + t + (u64)(w >> rbits) * nl];
            m[2 * i] = (u32)v; m[2 * i + 1] = (u32)(v >> 32);
        }
        b3_compress(cv, m, (w0 == 0 ? 1 : 0) | (w0 + 8 == words ? 10 : 0));
    }
    for (int i = 0; i < 8; i++) out[t * 8 + i] = cv[i];
}
__global__ void k_nodes(const u32* in, u32* out, u64 n) {
    u64 t = ID;
    if (t >= n) return;
    u32 cv[8], m[16];
    for (int i = 0; i < 8; i++) cv[i] = B3IV[i];
    for (int i = 0; i < 16; i++) m[i] = in[t * 16 + i];
    b3_compress(cv, m, 11);
    for (int i = 0; i < 8; i++) out[t * 8 + i] = cv[i];
}
// tree: levels leaves-first, 2 nl - 1 nodes of 32 bytes. Rows of cw are F; a codeword over E is
// two rows (rbits = 1), which gives the same bytes as hashing E values.
extern "C" int g_tree(const u64* cw, int rbits, int lbits, int a, u32* tree) {
    u64 nl = 1ULL << (lbits - a);
    if ((1 << (rbits + a)) % 8 || (1 << (rbits + a)) > 128) return fprintf(stderr, "g_tree: leaf size\n"), 1;
    k_leaves_rows<<<GRID(nl)>>>(cw, rbits, lbits, a, tree, nl);
    u64 at = 0;
    for (u64 n = nl; n > 1; n >>= 1) {
        k_nodes<<<GRID(n / 2)>>>(tree + at * 8, tree + (at + n) * 8, n / 2);
        at += n;
    }
    CK(cudaGetLastError());
    return 0;
}
__global__ void k_gather8(const u64* a, const u64* idx, u64* out, u64 n, int w) {
    u64 i = ID;
    if (i >= n * w) return;
    out[i] = a[idx[i / w] * w + i % w];
}
// out[i] = the w-word item idx[i] of a
extern "C" int g_gather(const u64* a, const u64* idx, u64 n, int w, u64* out) {
    if (!n) return 0;
    u64* di = (u64*)scratch(idx, n * 8);
    u64* d;
    CK(cudaMallocAsync(&d, n * w * 8, 0));
    k_gather8<<<GRID(n * w)>>>(a, di, d, n, w);
    CK(cudaMemcpy(out, d, n * w * 8, cudaMemcpyDeviceToHost));
    CK(cudaFreeAsync(d, 0));
    return 0;
}

// ------------------------------------------------------------------ tables over E

// index gather as runs of bits (src shift, dst shift, mask), as ctx.rs `Gather`
struct Run { u32 s, d; u64 m; };
struct Src { const u64* p; int nr; int pad; Run r[6]; E k; };
__device__ __forceinline__ u64 gat(const Src& s, u64 x) {
    u64 a = 0;
    for (int i = 0; i < s.nr; i++) a |= ((x >> s.r[i].s) & s.r[i].m) << s.r[i].d;
    return a;
}
__global__ void k_lin(E* out, u64 n, E c, const Src* src, int ns) {
    u64 x = ID;
    if (x >= n) return;
    E v = c;
    for (int i = 0; i < ns; i++) {
        Src s = src[i];
        v = eadd(v, emulf(s.k, s.p[gat(s, x)]));
    }
    out[x] = v;
}
// out[x] = c + sum_i k_i p_i[gather_i(x)], x < n
extern "C" int g_lin(E* out, u64 n, const E* c, const Src* src, int ns) {
    Src* d = ns ? (Src*)scratch(src, ns * sizeof(Src)) : nullptr;
    k_lin<<<GRID(n)>>>(out, n, *c, d, ns);
    return 0;
}

// eq(p, x) = lo[x & mask] hi[x >> lb]
struct Eq2 { const E *lo, *hi; int lb; };
__device__ __forceinline__ E eq_at(const Eq2& e, u64 x) { return emul(e.lo[x & ((1ULL << e.lb) - 1)], e.hi[x >> e.lb]); }
static void eq_host(const E* p, int n, std::vector<E>& t) {
    t.assign(1, {1, 0});
    for (int b = n - 1; b >= 0; b--) {
        std::vector<E> q(t.size() * 2);
        for (size_t i = 0; i < t.size(); i++) { E h = emul(t[i], p[b]); q[2 * i] = esub(t[i], h); q[2 * i + 1] = h; }
        t.swap(q);
    }
}
static int eq2(const E* p, int n, Eq2* o) {
    std::vector<E> lo, hi;
    o->lb = n / 2;
    eq_host(p, o->lb, lo);
    eq_host(p + o->lb, n - o->lb, hi);
    ring_need((lo.size() + hi.size()) * sizeof(E) + 128);
    o->lo = (E*)scratch(lo.data(), lo.size() * sizeof(E));
    o->hi = (E*)scratch(hi.data(), hi.size() * sizeof(E));
    return !(o->lo && o->hi);
}

__global__ void k_fold(const E* a, E* out, u64 half, E r) {
    u64 i = ID;
    if (i >= half) return;
    E x = a[2 * i];
    out[i] = eadd(x, emul(r, esub(a[2 * i + 1], x)));
}
// bind the lowest variable: out[i] = a[2i] + r (a[2i+1] - a[2i])
extern "C" int g_fold(const E* a, E* out, u64 half, const E* r) { k_fold<<<GRID(half)>>>(a, out, half, *r); return 0; }

// ------------------------------------------------------------------ LogUp-GKR

__global__ void k_tree1(const E* q, E* np, E* nq, u64 n) {
    u64 i = ID;
    if (i >= n) return;
    E a = q[2 * i], b = q[2 * i + 1];
    np[i] = eadd(a, b);
    nq[i] = emul(a, b);
}
__global__ void k_tree(const E* p, const E* q, E* np, E* nq, u64 n) {
    u64 i = ID;
    if (i >= n) return;
    E p0 = p[2 * i], p1 = p[2 * i + 1], q0 = q[2 * i], q1 = q[2 * i + 1];
    np[i] = eadd(emul(p0, q1), emul(p1, q0));
    nq[i] = emul(q0, q1);
}
extern "C" int g_frac_up(const E* p, const E* q, E* np, E* nq, u64 n) {
    if (p) k_tree<<<GRID(n)>>>(p, q, np, nq, n);
    else k_tree1<<<GRID(n)>>>(q, np, nq, n);
    return 0;
}
// One GKR layer keeps p, q interleaved as in the tree: entry i of (P0, P1) is p[2i], p[2i+1].
// Folding the low variable of x maps groups of four to two.
__global__ void k_gkr_fold(const E* a, E* out, u64 n, E r) {
    u64 i = ID;  // output index: pair i >> 1, side i & 1
    if (i >= n) return;
    u64 j = (i >> 1) * 4 + (i & 1);
    E x = a[j];
    out[i] = eadd(x, emul(r, esub(a[j + 2], x)));
}
extern "C" int g_gkr_fold(const E* a, E* out, u64 n, const E* r) { k_gkr_fold<<<GRID(n)>>>(a, out, n, *r); return 0; }
__global__ void k_gkr_round(const E* p, const E* q, u64 half, Eq2 eq, E lam, E* out) {
    E acc[2] = {{0, 0}, {0, 0}};
    EACH(i, half) {
        E e = eq_at(eq, i);
        E qa = q[4 * i], qb = q[4 * i + 1], qa1 = q[4 * i + 2], qb1 = q[4 * i + 3];
        E qa2 = esub(eadd(qa1, qa1), qa), qb2 = esub(eadd(qb1, qb1), qb);
        E f0, f2;
        if (p) {
            E pa = p[4 * i], pb = p[4 * i + 1], pa1 = p[4 * i + 2], pb1 = p[4 * i + 3];
            E pa2 = esub(eadd(pa1, pa1), pa), pb2 = esub(eadd(pb1, pb1), pb);
            f0 = eadd(emul(eadd(pa, emul(lam, qa)), qb), emul(pb, qa));
            f2 = eadd(emul(eadd(pa2, emul(lam, qa2)), qb2), emul(pb2, qa2));
        } else {
            f0 = eadd(eadd(qa, qb), emul(lam, emul(qa, qb)));
            f2 = eadd(eadd(qa2, qb2), emul(lam, emul(qa2, qb2)));
        }
        acc[0] = eadd(acc[0], emul(e, f0));
        acc[1] = eadd(acc[1], emul(e, f2));
    }
    block_sum(acc, 2, out);
}
// h(0), h(2) of a layer round; `pt` (m values) is the suffix point of eq, half = 2^m
extern "C" int g_gkr_round(const E* p, const E* q, int m, const E* pt, const E* lam, E* out) {
    Eq2 e;
    if (sum_init() || eq2(pt, m, &e)) return 1;
    k_gkr_round<<<NB, T>>>(p, q, 1ULL << m, e, *lam, d_sum);
    return sum_out(2, out);
}

// ------------------------------------------------------------------ opening

struct Claim { u64 off; int bits, lb; const E *lo, *hi; };
__global__ void k_claims(E* w, u64 off, u64 n, const E* const* los, const E* const* his, int nc, int lb) {
    u64 x = ID;
    if (x >= n) return;
    E v = {0, 0};
    for (int c = 0; c < nc; c++) v = eadd(v, emul(los[c][x & ((1ULL << lb) - 1)], his[c][x >> lb]));
    w[off + x] = v;
}
// w[off + x] = sum_c scale_c eq(pt_c, x), x < 2^bits
extern "C" int g_claims(E* w, u64 off, int bits, int nc, const E* pts, const E* scale) {
    int lb = bits / 2;
    std::vector<const E*> los, his;
    std::vector<E> t;
    ring_need(nc * (((1ULL << lb) + (1ULL << (bits - lb))) * sizeof(E) + 128 + 16) + 128);
    for (int c = 0; c < nc; c++) {
        eq_host(pts + c * bits, lb, t);
        los.push_back((E*)scratch(t.data(), t.size() * sizeof(E)));
        eq_host(pts + c * bits + lb, bits - lb, t);
        for (auto& x : t) x = emul(x, scale[c]);
        his.push_back((E*)scratch(t.data(), t.size() * sizeof(E)));
    }
    const E* const* dl = (const E* const*)scratch(los.data(), nc * sizeof(E*));
    const E* const* dh = (const E* const*)scratch(his.data(), nc * sizeof(E*));
    u64 n = 1ULL << bits;
    k_claims<<<GRID(n)>>>(w, off, n, dl, dh, nc, lb);
    CK(cudaGetLastError());
    return 0;
}
// sums of w p over pairs: at 0, 1, 2. hi: pairs (i, i + half), else (2i, 2i + 1). pf: p over F
__global__ void k_round3(const E* w, const E* p, const u64* pf, u64 half, int hi, E* out) {
    E acc[3] = {{0, 0}, {0, 0}, {0, 0}};
    EACH(i, half) {
        u64 i0 = hi ? i : 2 * i, i1 = hi ? i + half : 2 * i + 1;
        E w0 = w[i0], w1 = w[i1], w2 = esub(eadd(w1, w1), w0);
        if (pf) {
            u64 p0 = pf[i0], p1 = pf[i1], p2 = fsub(fadd(p1, p1), p0);
            acc[0] = eadd(acc[0], emulf(w0, p0)); acc[1] = eadd(acc[1], emulf(w1, p1)); acc[2] = eadd(acc[2], emulf(w2, p2));
        } else {
            E p0 = p[i0], p1 = p[i1], p2 = esub(eadd(p1, p1), p0);
            acc[0] = eadd(acc[0], emul(w0, p0)); acc[1] = eadd(acc[1], emul(w1, p1)); acc[2] = eadd(acc[2], emul(w2, p2));
        }
    }
    block_sum(acc, 3, out);
}
extern "C" int g_round3(const E* w, const E* p, const u64* pf, u64 half, int hi, E* out) {
    if (sum_init()) return 1;
    k_round3<<<NB, T>>>(w, p, pf, half, hi, d_sum);
    return sum_out(3, out);
}
__global__ void k_fold_hi(const E* a, const u64* af, E* out, u64 half, E r) {
    u64 i = ID;
    if (i >= half) return;
    if (af) {
        E v = emulf(r, fsub(af[i + half], af[i]));
        out[i] = {fadd(v.a, af[i]), v.b};
    } else {
        E x = a[i];
        out[i] = eadd(x, emul(r, esub(a[i + half], x)));
    }
}
extern "C" int g_fold_hi(const E* a, const u64* af, E* out, u64 half, const E* r) { k_fold_hi<<<GRID(half)>>>(a, af, out, half, *r); return 0; }

// ------------------------------------------------------------------ proof of work

__global__ void k_grind(const u32* st, u64 base, u64 n, u64 mask, u64* best) {
    u64 i = ID;
    if (i >= n) return;
    u64 x = base + i;
    u32 cv[8], m[16];
    for (int j = 0; j < 8; j++) { cv[j] = B3IV[j]; m[j] = st[j]; m[8 + j] = 0; }
    m[8] = (u32)x; m[9] = (u32)(x >> 32);
    b3_compress(cv, m, 11, 40);
    if (!((((u64)cv[1] << 32) | cv[0]) & mask)) atomicMin((unsigned long long*)best, (unsigned long long)x);
}
// the smallest nonce whose BLAKE3(state, nonce) has `bits` trailing zero bits
extern "C" int g_grind(const u32* state, int bits, u64* nonce) {
    ring_need(256);
    const u32* st = (const u32*)scratch(state, 32);
    u64 none = ~0ULL, n = 1ULL << (bits < 20 ? 20 : bits > 27 ? 27 : bits), r = none;
    u64* best = (u64*)scratch(&none, 8);
    for (u64 b = 0; r == none; b += n) {
        k_grind<<<GRID(n)>>>(st, b, n, (1ULL << bits) - 1, best);
        CK(cudaMemcpy(&r, best, 8, cudaMemcpyDeviceToHost));
    }
    *nonce = r;
    return 0;
}

#include "witness.inc"
