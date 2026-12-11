// Reed-Solomon row encoding on the GPU (Goldilocks): rows of C coefficients -> 2C evaluations,
// written column-major to the host (column j holds the R values of all rows at position j).
// Same evaluation order as src/ntt.rs (natural order, powers of the 2C-th root of unity).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <chrono>
#include <thread>
#include <vector>

#define P 0xffffffff00000001ULL
#define EPS 0xffffffffULL

__device__ __forceinline__ uint64_t gl_reduce(uint64_t lo, uint64_t hi) {
    uint64_t hi_hi = hi >> 32, hi_lo = hi & EPS;
    uint64_t t0 = lo - hi_hi;
    if (lo < hi_hi) t0 -= EPS;
    uint64_t t1 = hi_lo * EPS;
    uint64_t r = t0 + t1;
    if (r < t0) r += EPS;
    if (r >= P) r -= P;
    return r;
}
__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) { return gl_reduce(a * b, __umul64hi(a, b)); }
__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s < a || s >= P) s -= P;
    return s;
}
__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P - b; }

// place row r's C coefficients bit-reversed into its 2C slot (zeros elsewhere were memset)
__global__ void scatter(const uint64_t* in, uint64_t* out, uint64_t nrows, int cbits, int lbits) {
    uint64_t id = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t c = 1ULL << cbits;
    if (id >= nrows * c) return;
    uint64_t r = id >> cbits, t = id & (c - 1);
    uint64_t rev = __brevll(t) >> (64 - lbits);
    out[(r << lbits) + rev] = in[id];
}

__global__ void stage(uint64_t* a, const uint64_t* tw, uint64_t nrows, int lbits, int s) {
    // butterflies of length 2^s within rows of length 2^lbits
    uint64_t id = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t halfn = 1ULL << (lbits - 1);
    if (id >= nrows * halfn) return;
    uint64_t r = id >> (lbits - 1), b = id & (halfn - 1);
    uint64_t half = 1ULL << (s - 1);
    uint64_t blk = b >> (s - 1), k = b & (half - 1);
    uint64_t base = (r << lbits) + (blk << s);
    uint64_t w = tw[k << (lbits - s)];
    uint64_t u = a[base + k], v = gl_mul(w, a[base + k + half]);
    a[base + k] = gl_add(u, v);
    a[base + k + half] = gl_sub(u, v);
}

__global__ void transpose(const uint64_t* a, uint64_t* out, uint64_t nrows, int lbits, uint64_t j0, uint64_t w) {
    // out[(j - j0) * nrows + r] = a[r * 2^lbits + j], j in [j0, j0 + w)
    uint64_t id = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (id >= nrows * w) return;
    uint64_t jj = id / nrows, r = id % nrows;
    out[id] = a[(r << lbits) + j0 + jj];
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "cuda: %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

// tw: host twiddles w^0..w^(2C/2 - 1) for the 2C-th root of unity
extern "C" int bfp_gpu_encode(const uint64_t* data, int rbits, int cbits, int lbits, const uint64_t* tw, uint64_t* cw_out) {
    uint64_t R = 1ULL << rbits, C = 1ULL << cbits;
    uint64_t L = 1ULL << lbits;
    uint64_t *d_in, *d_a, *d_tw, *d_t;
    // rows in batches so that input + codeword fit comfortably
    uint64_t batch = R;
    size_t freeb, totalb;
    CK(cudaMemGetInfo(&freeb, &totalb));
    while (batch > 1 && (batch * C + batch * L) * 8 + (64ULL << 20) * 8 > freeb * 0.8) batch >>= 1;
    uint64_t tw_n = L / 2;
    uint64_t wblk = 1ULL << 12;  // columns per transpose block: about 2^24 values per copy
    while (wblk * batch < (1ULL << 24) && wblk < L) wblk <<= 1;
    CK(cudaMalloc(&d_tw, tw_n * 8));
    CK(cudaMemcpy(d_tw, tw, tw_n * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_in, batch * C * 8));
    CK(cudaMalloc(&d_a, batch * L * 8));
    CK(cudaMalloc(&d_t, batch * wblk * 8));
    uint64_t* h_t;
    CK(cudaMallocHost(&h_t, batch * wblk * 8));
    const int T = 256;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_h2d = 0, t_k = 0, t_d2h = 0, t_cp = 0, t;
    for (uint64_t r0 = 0; r0 < R; r0 += batch) {
        t = now();
        CK(cudaMemcpy(d_in, data + r0 * C, batch * C * 8, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_a, 0, batch * L * 8));
        CK(cudaDeviceSynchronize());
        t_h2d += now() - t; t = now();
        uint64_t n = batch * C;
        scatter<<<(n + T - 1) / T, T>>>(d_in, d_a, batch, cbits, lbits);
        uint64_t nb = batch * (L / 2);
        for (int s = 1; s <= lbits; s++) stage<<<(nb + T - 1) / T, T>>>(d_a, d_tw, batch, lbits, s);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        t_k += now() - t;
        for (uint64_t j0 = 0; j0 < L; j0 += wblk) {
            t = now();
            uint64_t w = wblk < L - j0 ? wblk : L - j0;
            uint64_t m = batch * w;
            transpose<<<(m + T - 1) / T, T>>>(d_a, d_t, batch, lbits, j0, w);
            CK(cudaMemcpy(h_t, d_t, m * 8, cudaMemcpyDeviceToHost));
            t_d2h += now() - t; t = now();
            // column j of this batch goes to cw_out[j * R + r0 .. + batch]
            if (batch == R) {
                // parallel copy: the destination pages are first touched here
                unsigned nth = std::thread::hardware_concurrency();
                if (nth < 1) nth = 1;
                if (nth > 32) nth = 32;
                std::vector<std::thread> th;
                uint64_t per = (m + nth - 1) / nth;
                for (unsigned i = 0; i < nth; i++) {
                    uint64_t a = i * per, b = a + per < m ? a + per : m;
                    if (a >= b) break;
                    th.emplace_back([=] { memcpy(cw_out + j0 * R + a, h_t + a, (b - a) * 8); });
                }
                for (auto& x : th) x.join();
            } else {
                unsigned nth = std::thread::hardware_concurrency();
                if (nth < 1) nth = 1;
                if (nth > 32) nth = 32;
                std::vector<std::thread> th;
                uint64_t per = (w + nth - 1) / nth;
                for (unsigned i = 0; i < nth; i++) {
                    uint64_t a = i * per, b = a + per < w ? a + per : w;
                    if (a >= b) break;
                    th.emplace_back([=] {
                        for (uint64_t jj = a; jj < b; jj++) memcpy(cw_out + (j0 + jj) * R + r0, h_t + jj * batch, batch * 8);
                    });
                }
                for (auto& x : th) x.join();
            }
            t_cp += now() - t;
        }
    }
    if (!getenv("BFP_QUIET")) fprintf(stderr, "    gpu encode: batch %llu, h2d %.2fs, kernels %.2fs, d2h %.2fs, host copy %.2fs\n", (unsigned long long)batch, t_h2d, t_k, t_d2h, t_cp);
    cudaFreeHost(h_t);
    cudaFree(d_t);
    cudaFree(d_a);
    cudaFree(d_in);
    cudaFree(d_tw);
    return 0;
}
