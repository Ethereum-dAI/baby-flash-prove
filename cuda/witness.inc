// Included by prover.cu: constraint sumchecks and the integer model's witness on the GPU.

typedef long long i64;
HD u64 of_i(i64 x) { return x < 0 ? (u64)x + P : (u64)x; }
HD i64 to_i(u64 x) { return x > P / 2 ? -(i64)(P - x) : (i64)x; }

// ------------------------------------------------------------------ sumcheck pieces

struct TermC { E c; int n; int o[7]; };
// sums over pairs of eq(i) sum_t c_t prod tables at points s in `pts` (a bit mask over 0..5)
__global__ void k_round(const E* const* tabs, int nt, u64 half, const TermC* terms, int ntm, int pts, int use_eq, Eq2 eq, E* out) {
    E acc[MAXK];
    int np = __popc(pts), top = 31 - __clz(pts);
    for (int j = 0; j < np; j++) acc[j] = {0, 0};
    E v[8], d[8];
    EACH(i, half) {
        for (int k = 0; k < nt; k++) { v[k] = tabs[k][2 * i]; d[k] = esub(tabs[k][2 * i + 1], v[k]); }
        E e = use_eq ? eq_at(eq, i) : E{1, 0};
        for (int s = 0, j = 0; s <= top; s++) {
            if (s) for (int k = 0; k < nt; k++) v[k] = eadd(v[k], d[k]);
            if (!((pts >> s) & 1)) continue;
            E g = {0, 0};
            for (int t = 0; t < ntm; t++) {
                E p = terms[t].c;
                for (int o = 0; o < terms[t].n; o++) p = emul(p, v[terms[t].o[o]]);
                g = eadd(g, p);
            }
            acc[j] = eadd(acc[j], use_eq ? emul(e, g) : g);
            j++;
        }
    }
    block_sum(acc, np, out);
}
extern "C" int g_round(const E* const* tabs, int nt, u64 half, const TermC* terms, int ntm, int pts, const E* eqpt, int m, E* out) {
    if (nt > 8 || sum_init()) return 1;
    Eq2 e = {nullptr, nullptr, 0};
    ring_need(4096);
    if (eqpt && eq2(eqpt, m, &e)) return 1;
    // eq2's tables and these two arrays must be alive together
    const E* const* dt = (const E* const*)scratch(tabs, nt * sizeof(E*));
    const TermC* dm = (const TermC*)scratch(terms, ntm * sizeof(TermC));
    k_round<<<NB, T>>>(dt, nt, half, dm, ntm, pts, eqpt != nullptr, e, d_sum);
    return sum_out(__builtin_popcount(pts), out);
}
__global__ void k_tab(E* out, u64 n, const E* tbl, int sh, u64 mask) { u64 x = ID; if (x < n) out[x] = tbl[(x >> sh) & mask]; }
// out[x] = tbl[(x >> sh) mod len], len a power of two
extern "C" int g_tab(E* out, u64 n, const E* tbl, u64 len, int sh) {
    const E* t = (const E*)scratch(tbl, len * sizeof(E));
    k_tab<<<GRID(n)>>>(out, n, t, sh, len - 1);
    return 0;
}
// Folded attention tensors (ctx.rs `Shape::Fold`): padded index of entry y of the squares
// [p][i][j] (diag = 0) or of the diagonals [p][i] (diag = 1)
HD u64 fold_src(u64 y, int tb, int diag) {
    u64 m = (1ULL << tb) - 1;
    if (diag) { u64 i = y & m; return i | i << tb | 1ULL << (2 * tb) | (y >> tb) << (2 * tb + 1); }
    u64 j = y & m, i = (y >> tb) & m, p = (y >> (2 * tb)) << (2 * tb + 1);
    return j <= i ? j | i << tb | p : (~j & m) | (~i & m) << tb | 1ULL << (2 * tb) | p;
}
static const E* eq_dev(const E* p, int n, E scale) {
    std::vector<E> t;
    eq_host(p, n, t);
    for (auto& x : t) x = emul(x, scale);
    return (const E*)scratch(t.data(), t.size() * sizeof(E));
}
__global__ void k_fold_tab(E* out, u64 n, int tb, const E* ej, const E* ei, const E* ep, const E* di, const E* dp) {
    u64 x = ID, m = (1ULL << tb) - 1;
    if (x >= n) return;
    u64 j = x & m, i = (x >> tb) & m, h = x >> (2 * tb);
    E v = {0, 0};
    if (j <= i) {
        if (!(h & 1)) v = emul(emul(ej[j], ei[i]), ep[h >> 1]);
        else if (j < i) v = emul(emul(ej[~j & m], ei[~i & m]), ep[h >> 1]);
        else v = emul(di[i], dp[h >> 1]);
    }
    out[x] = v;
}
// eq(sq, square entry of x) + c eq(di, diagonal entry of x), 0 where x is not stored
extern "C" int g_fold_tab(E* out, u64 n, int tb, int hb, const E* sq, const E* di, const E* c) {
    E one = {1, 0};
    ring_need(((4ULL << tb) + (2ULL << hb)) * sizeof(E) + 512);
    const E *a = eq_dev(sq, tb, one), *b = eq_dev(sq + tb, tb, one), *p = eq_dev(sq + 2 * tb, hb - 1, one), *d = eq_dev(di, tb, one), *q = eq_dev(di + tb, hb - 1, *c);
    if (!(a && b && p && d && q)) return 1;
    k_fold_tab<<<GRID(n)>>>(out, n, tb, a, b, p, d, q);
    return 0;
}
__global__ void k_fold_claims(E* w, u64 n, u64 base, int tb, int diag, int nc, const E* const* tabs) {
    u64 y = ID;
    if (y >= n) return;
    u64 x = fold_src(base + y, tb, diag), m = (1ULL << tb) - 1;
    E v = w[y];
    for (int c = 0; c < nc; c++) v = eadd(v, emul(emul(tabs[3 * c][x & m], tabs[3 * c + 1][(x >> tb) & m]), tabs[3 * c + 2][x >> (2 * tb)]));
    w[y] = v;
}
// w[y] += sum_c scale_c eq(pt_c, padded index of entry base + y)
extern "C" int g_fold_claims(E* w, u64 n, u64 base, int tb, int hb, int diag, int nc, const E* pts, const E* scale) {
    std::vector<const E*> t;
    ring_need(nc * (((2ULL << tb) + (1ULL << hb)) * sizeof(E) + 256) + 128);
    for (int c = 0; c < nc; c++) {
        const E* p = pts + c * (2 * tb + hb);
        t.push_back(eq_dev(p, tb, {1, 0}));
        t.push_back(eq_dev(p + tb, tb, {1, 0}));
        t.push_back(eq_dev(p + 2 * tb, hb, scale[c]));
        if (!(t[3 * c] && t[3 * c + 1] && t[3 * c + 2])) return 1;
    }
    const E* const* d = (const E* const*)scratch(t.data(), t.size() * sizeof(E*));
    k_fold_claims<<<GRID(n)>>>(w, n, base, tb, diag, nc, d);
    return 0;
}
__global__ void k_pack(Src s, u64* out, u64 n) { u64 y = ID; if (y < n) out[y] = s.p[gat(s, y)]; }
// out[y] = p[gather(y)]
extern "C" int g_pack(const Src* s, u64* out, u64 n) { k_pack<<<GRID(n)>>>(*s, out, n); return 0; }
__global__ void k_pack_fold(const u64* d, u64* out, u64 n, u64 base, int tb, int diag) { u64 y = ID; if (y < n) out[y] = d[fold_src(base + y, tb, diag)]; }
extern "C" int g_pack_fold(const u64* d, u64* out, u64 n, u64 base, int tb, int diag) { k_pack_fold<<<GRID(n)>>>(d, out, n, base, tb, diag); return 0; }
__global__ void k_evals(const u64* const* f, int nf, u64 n, Eq2 eq, E* out) {
    E acc[MAXK];
    for (int k = 0; k < nf; k++) acc[k] = {0, 0};
    EACH(i, n) {
        E e = eq_at(eq, i);
        for (int k = 0; k < nf; k++) { u64 v = f[k][i]; if (v) acc[k] = eadd(acc[k], emulf(e, v)); }
    }
    block_sum(acc, nf, out);
}
// the multilinear extensions of nf tensors of 2^bits values at pt
extern "C" int g_evals(const u64* const* f, int nf, int bits, const E* pt, E* out) {
    Eq2 e;
    if (sum_init()) return 1;
    for (int k = 0; k < nf; k += MAXK) {
        if (eq2(pt, bits, &e)) return 1;
        int m = nf - k < MAXK ? nf - k : MAXK;
        ring_need(256);
        const u64* const* d = (const u64* const*)scratch(f + k, m * sizeof(u64*));
        k_evals<<<NB, T>>>(d, m, 1ULL << bits, e, d_sum);
        if (sum_out(m, out + k)) return 1;
    }
    return 0;
}
__global__ void k_eval(const u64* f, u64 n, Eq2 eq, E* out) {
    E acc[1] = {{0, 0}};
    EACH(i, n) if (f[i]) acc[0] = eadd(acc[0], emulf(eq_at(eq, i), f[i]));
    block_sum(acc, 1, out);
}
// the multilinear extension of f at pt
extern "C" int g_eval(const u64* f, int bits, const E* pt, E* out) {
    Eq2 e;
    if (sum_init() || eq2(pt, bits, &e)) return 1;
    k_eval<<<NB, T>>>(f, 1ULL << bits, e, d_sum);
    return sum_out(1, out);
}
__global__ void k_contract(Src s, u64 ny, int sb, u64 ns, const E* e, E* out) {
    u64 y = ID;
    if (y >= ny) return;
    const u64* p = s.p + gat(s, y);
    E a = {0, 0};
    for (u64 i = 0; i < ns; i++) { u64 v = p[i << sb]; if (v) a = eadd(a, emulf(e[i], v)); }
    out[y] = a;
}
// host out[y] = sum_i e[i] p[gather(y) + (i << sb)], y < ny
extern "C" int g_contract(const Src* s, u64 ny, int sb, u64 ns, const E* e, E* out) {
    const E* de = (const E*)scratch(e, ns * sizeof(E));
    E* d;
    CK(cudaMallocAsync(&d, ny * sizeof(E), 0));
    k_contract<<<GRID(ny)>>>(*s, ny, sb, ns, de, d);
    CK(cudaMemcpy(out, d, ny * sizeof(E), cudaMemcpyDeviceToHost));
    CK(cudaFreeAsync(d, 0));
    return 0;
}

// attention scores, layout [h][i][j]: sum_c q[i, h, c] k[j, h, c]
__device__ __forceinline__ i64 score(const u64* q, const u64* k, u64 x, int tb, int db, int dhb) {
    u64 m = (1ULL << tb) - 1, j = x & m, i = (x >> tb) & m, h = x >> (2 * tb);
    const u64 *a = q + (i << db) + (h << dhb), *b = k + (j << db) + (h << dhb);
    i64 s = 0;
    for (int c = 0; c < 1 << dhb; c++) s += to_i(a[c]) * to_i(b[c]);
    return s;
}
// ex-weighted values, layout [i][h][c]: sum_{j <= i} ex[h, i, j] v[j, h, c]
__device__ __forceinline__ i64 mixed(const u64* ex, const u64* v, u64 x, int tb, int db, int dhb) {
    u64 i = x >> db, hc = x & ((1ULL << db) - 1), h = hc >> dhb;
    const u64* e = ex + (h << (2 * tb)) + (i << tb);
    i64 s = 0;
    for (u64 j = 0; j <= i; j++) s += (i64)e[j] * to_i(v[(j << db) + hc]);
    return s;
}
__global__ void k_score(const u64* q, const u64* k, E* out, u64 n, int tb, int db, int dhb) { u64 x = ID; if (x < n) out[x] = {of_i(score(q, k, x, tb, db, dhb)), 0}; }
__global__ void k_mixed(const u64* ex, const u64* v, E* out, u64 n, int tb, int db, int dhb) { u64 x = ID; if (x < n) out[x] = {of_i(mixed(ex, v, x, tb, db, dhb)), 0}; }
extern "C" int g_score(const u64* q, const u64* k, E* out, int tb, int db, int dhb) { u64 n = 1ULL << (2 * tb + db - dhb); k_score<<<GRID(n)>>>(q, k, out, n, tb, db, dhb); return 0; }
extern "C" int g_mixed(const u64* ex, const u64* v, E* out, int tb, int db, int dhb) { u64 n = 1ULL << (tb + db); k_mixed<<<GRID(n)>>>(ex, v, out, n, tb, db, dhb); return 0; }

// ------------------------------------------------------------------ witness. Conditions that make
// the integer model undefined add to `bad`; the caller refuses the request if it is not 0.

static thread_local u32* d_bad = nullptr;
extern "C" int g_bad_reset() { if (!d_bad) CK(cudaMalloc(&d_bad, 4)); CK(cudaMemsetAsync(d_bad, 0, 4)); return 0; }
extern "C" int g_bad(u32* out) { CK(cudaMemcpy(out, d_bad, 4, cudaMemcpyDeviceToHost)); return 0; }
#define BAD(c) do { if (c) atomicAdd(bad, 1u); } while (0)
HD bool in_bits(i64 x, int b) { return x >= -(1LL << (b - 1)) && x < (1LL << (b - 1)); }

__global__ void k_embed(const u64* e, const u64* pe, const u32* tok, u64* x, u64 n, int db) {
    u64 i = ID;
    if (i < n) x[i] = fadd(e[((u64)tok[i >> db] << db) + (i & ((1ULL << db) - 1))], pe[i]);
}
extern "C" int g_embed(const u64* e, const u64* pe, const u32* tok, u64* x, int tb, int db) {
    const u32* t = (const u32*)scratch(tok, 4ULL << tb);
    u64 n = 1ULL << (tb + db);
    k_embed<<<GRID(n)>>>(e, pe, t, x, n, db);
    return 0;
}
__global__ void k_addx(const u64* a, const u64* b, u64* o, u64 n, u32* bad) {
    u64 i = ID;
    if (i >= n) return;
    u64 v = fadd(a[i], b[i]);
    BAD(!in_bits(to_i(v), 22));
    o[i] = v;
}
extern "C" int g_addx(const u64* a, const u64* b, u64* o, u64 n) { k_addx<<<GRID(n)>>>(a, b, o, n, d_bad); return 0; }
__global__ void k_lut(const u64* h, const u64* tab, u64* g, u64 n, u32* bad) {
    u64 i = ID;
    if (i >= n) return;
    i64 k = to_i(h[i]) + 32768;
    if (k < 0 || k > 65535) { atomicAdd(bad, 1u); return; }
    g[i] = tab[k];
}
extern "C" int g_lut(const u64* h, const u64* tab, u64* g, u64 n) { k_lut<<<GRID(n)>>>(h, tab, g, n, d_bad); return 0; }

struct LnC { int tb, db, dr, mln, kln; i64 eps; };
// one thread per row for the statistics, then one per entry
__global__ void k_ln_row(const u64* x, u64* const* o, LnC c, u32* bad) {
    u64 i = ID;
    if (i >= (1ULL << c.tb)) return;
    const u64* r = x + (i << c.db);
    i64 s = 0;
    for (int k = 0; k < c.dr; k++) s += to_i(r[k]);
    i64 a = s + c.dr / 2, mu = a / c.dr;
    if (a % c.dr < 0) mu--;
    i64 v = 0;
    for (int k = 0; k < c.dr; k++) { i64 d = to_i(r[k]) - mu; v += d * d; }
    BAD(v < 0 || v >= (1LL << 60));
    i64 q = v + c.eps, g = (i64)sqrt((double)q);
    while (g * g > q) g--;
    while ((g + 1) * (g + 1) <= q) g++;
    i64 rc = (1LL << c.mln) / g;
    BAD(!in_bits(mu, 22) || g >= (1LL << 28) || rc >= (1LL << 30));
    o[0][i] = of_i(mu); o[1][i] = of_i(a - c.dr * mu); o[2][i] = of_i(v); o[3][i] = of_i(g);
    o[4][i] = of_i(q - g * g); o[5][i] = of_i(rc); o[6][i] = of_i((1LL << c.mln) - rc * g);
}
__global__ void k_ln_ent(const u64* x, u64* const* o, LnC c, u32* bad) {
    u64 id = ID;
    if (id >= (1ULL << (c.tb + c.db))) return;
    u64 i = id >> c.db, k = id & ((1ULL << c.db) - 1);
    i64 a = k < (u64)c.dr ? (to_i(x[id]) - to_i(o[0][i])) * (i64)o[5][i] : 0;
    i64 t = a + (1LL << (c.kln - 1)), w = t >> c.kln;
    BAD(!in_bits(w, 16));
    o[7][id] = of_i(w);
    o[8][id] = of_i(t - (w << c.kln));
}
// outputs: mu rmu V sigma e1 Rc rho2 w rw
extern "C" int g_layernorm(const u64* x, u64* const* outs, const LnC* c) {
    u64* const* o = (u64* const*)scratch(outs, 9 * sizeof(u64*));
    k_ln_row<<<GRID(1ULL << c->tb)>>>(x, o, *c, d_bad);
    k_ln_ent<<<GRID(1ULL << (c->tb + c->db))>>>(x, o, *c, d_bad);
    return 0;
}

__global__ void k_todbl(const u64* a, double* o, u64 n) { u64 i = ID; if (i < n) o[i] = (double)to_i(a[i]); }
__global__ void k_rq(const double* acc, const u64* b, u64* y, u64* r, u64 n, int nb, int k, int ybits, u32* bad) {
    u64 i = ID;
    if (i >= n) return;
    BAD(fabs(acc[i]) >= 9007199254740992.0);
    i64 t = (i64)acc[i] + to_i(b[i & ((1ULL << nb) - 1)]) + (1LL << (k - 1)), q = t >> k;
    BAD(!in_bits(q, ybits));
    y[i] = of_i(q);
    r[i] = of_i(t - (q << k));
}
static cublasHandle_t blas() { static thread_local cublasHandle_t h = nullptr; if (!h) cublasCreate(&h); return h; }
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublas: %d at %s:%d\n", (int)e_, __FILE__, __LINE__); return 1; } } while (0)
// y = rq(a W + b, k), r its remainder. a: 2^tb x 2^kb, W: 2^kb x 2^nb. Exact in f64: the caller
// checks 2^kb max|a| max|W| < 2^53, so every partial sum is an exact integer.
extern "C" int g_matmul(const u64* a, const u64* w, const u64* b, u64* y, u64* r, int tb, int kb, int nb, int k, int ybits) {
    u64 na = 1ULL << (tb + kb), nw = 1ULL << (kb + nb), ny = 1ULL << (tb + nb);
    double *da, *dw, *dy;
    CK(cudaMallocAsync(&da, na * 8, 0)); CK(cudaMallocAsync(&dw, nw * 8, 0)); CK(cudaMallocAsync(&dy, ny * 8, 0));
    k_todbl<<<GRID(na)>>>(a, da, na);
    k_todbl<<<GRID(nw)>>>(w, dw, nw);
    double one = 1, zero = 0;
    CB(cublasDgemm(blas(), CUBLAS_OP_N, CUBLAS_OP_N, 1 << nb, 1 << tb, 1 << kb, &one, dw, 1 << nb, da, 1 << kb, &zero, dy, 1 << nb));
    k_rq<<<GRID(ny)>>>(dy, b, y, r, ny, nb, k, ybits, d_bad);
    CK(cudaFreeAsync(da, 0)); CK(cudaFreeAsync(dw, 0)); CK(cudaFreeAsync(dy, 0));
    return 0;
}

struct AttC { int tb, db, dhb, ks, ky, pr, hcov, denpad; };
// one block per row (h, i): scores, first arg-max, u, rs, o, ex, den, R, rR
__global__ void k_softmax(const u64* q, const u64* k, const u64* EX, u64* const* o, AttC c, u32* bad) {
    __shared__ i64 best[T], pos[T], sum[T];
    u64 row = blockIdx.x, t = 1ULL << c.tb, i = row & (t - 1);
    i64 bm = LLONG_MIN, bj = 0;
    u64 base = row << c.tb;
    if ((row >> c.tb) >= (u64)c.hcov) {  // a head that is not stored: zeros, constant denominator
        for (u64 j = threadIdx.x; j < t; j += T) for (int k = 0; k < 4; k++) o[k][base + j] = 0;
        if (threadIdx.x == 0) { o[4][row] = 0; o[5][row] = c.denpad; o[6][row] = (1LL << c.pr) / c.denpad; o[7][row] = (1LL << c.pr) % c.denpad; }
        return;
    }
    for (u64 j = threadIdx.x; j <= i; j += T) {
        i64 s = score(q, k, base + j, c.tb, c.db, c.dhb);
        o[0][base + j] = (u64)s;  // u's slot holds the raw score until the maximum is known
        if (s > bm) { bm = s; bj = j; }
    }
    best[threadIdx.x] = bm; pos[threadIdx.x] = bj;
    __syncthreads();
    for (int h = T / 2; h; h >>= 1) {
        int a = threadIdx.x;
        if (a < h && (best[a + h] > best[a] || (best[a + h] == best[a] && pos[a + h] < pos[a]))) { best[a] = best[a + h]; pos[a] = pos[a + h]; }
        __syncthreads();
    }
    bm = best[0]; bj = pos[0];
    i64 sm = 0;
    for (u64 j = threadIdx.x; j < t; j += T) {
        i64 u = 0, r = 0;
        if (j <= i) {
            i64 d = bm - (i64)o[0][base + j];
            u = d >> c.ks;
            r = d - (u << c.ks);
            if (u > 65535) { atomicAdd(bad, 1u); u = 65535; }
        }
        u64 e = j <= i ? EX[u] : 0;  // zeros above the diagonal
        o[0][base + j] = u; o[1][base + j] = r; o[2][base + j] = j == (u64)bj; o[3][base + j] = e;
        sm += e;
    }
    __syncthreads();
    sum[threadIdx.x] = sm;
    __syncthreads();
    for (int h = T / 2; h; h >>= 1) { if (threadIdx.x < h) sum[threadIdx.x] += sum[threadIdx.x + h]; __syncthreads(); }
    if (threadIdx.x == 0) {
        i64 den = sum[0], R = (1LL << c.pr) / den;
        o[4][row] = of_i(bm); o[5][row] = den; o[6][row] = R; o[7][row] = (1LL << c.pr) - R * den;
    }
}
__global__ void k_att_y(const u64* v, u64* const* o, AttC c, u32* bad) {
    u64 x = ID;
    if (x >= (1ULL << (c.tb + c.db))) return;
    u64 i = x >> c.db, h = (x & ((1ULL << c.db) - 1)) >> c.dhb;
    i64 z = mixed(o[3], v, x, c.tb, c.db, c.dhb), R = (i64)o[6][(h << c.tb) + i];
    __int128 w = (__int128)z * R;
    BAD(w >= ((__int128)1 << 62) || w <= -((__int128)1 << 62));
    i64 t = (i64)w + (1LL << (c.ky - 1)), y = t >> c.ky;
    BAD(!in_bits(y, 16));
    o[8][x] = of_i(y);
    o[9][x] = of_i(t - (y << c.ky));
}
// outputs: u rs o ex (T x T per head), mx den R rR (per row), y y.r
extern "C" int g_attention(const u64* q, const u64* k, const u64* v, const u64* EX, u64* const* outs, const AttC* c) {
    u64* const* o = (u64* const*)scratch(outs, 10 * sizeof(u64*));
    k_softmax<<<1u << (c->tb + c->db - c->dhb), T>>>(q, k, EX, o, *c, d_bad);
    k_att_y<<<GRID(1ULL << (c->tb + c->db))>>>(v, o, *c, d_bad);
    return 0;
}

__global__ void k_logit_d(const double* acc, const u64* bh, const u32* y, const u64* g, u64* d, int vb, int cb, u64 vreal, u64 vcov, i64 big, u32* bad) {
    u64 x = ID;
    if (x >= (1ULL << (vb + cb))) return;
    u64 i = x >> vb, v = x & ((1ULL << vb) - 1);
    if (v >= vcov) { d[x] = 0; return; }  // not stored
    i64 lg = (i64)acc[x] + to_i(bh[v]) - (v >= vreal ? big : 0);
    i64 e = to_i(g[i]) - lg - (v < y[i] ? 1 : 0);
    BAD(e < 0 || e >= (1LL << 48));
    d[x] = of_i(e);
}
__global__ void k_logit_g(const double* acc, const u64* bh, const u32* y, u64* g, int vb, int cb) {
    u64 i = ID;
    if (i < (1ULL << cb)) g[i] = of_i((i64)acc[(i << vb) + y[i]] + to_i(bh[y[i]]));
}
// g[i] = logit of the reply token, d[i, v] = g[i] - logit(v) - [v < y_i]; negative d: not the arg-max
extern "C" int g_logits(const u64* wsel, const u64* wh, const u64* bh, const u32* y, u64* g, u64* d, int cb, int vb, int db, u64 vreal, u64 vcov, i64 big) {
    u64 na = 1ULL << (cb + db), nw = 1ULL << (vb + db), ny = 1ULL << (cb + vb);
    double *da, *dw, *dy;
    CK(cudaMallocAsync(&da, na * 8, 0)); CK(cudaMallocAsync(&dw, nw * 8, 0)); CK(cudaMallocAsync(&dy, ny * 8, 0));
    k_todbl<<<GRID(na)>>>(wsel, da, na);
    k_todbl<<<GRID(nw)>>>(wh, dw, nw);
    double one = 1, zero = 0;
    CB(cublasDgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, 1 << vb, 1 << cb, 1 << db, &one, dw, 1 << db, da, 1 << db, &zero, dy, 1 << vb));
    const u32* ty = (const u32*)scratch(y, 4ULL << cb);
    k_logit_g<<<GRID(1ULL << cb)>>>(dy, bh, ty, g, vb, cb);
    k_logit_d<<<GRID(ny)>>>(dy, bh, ty, g, d, vb, cb, vreal, vcov, big, d_bad);
    CK(cudaFreeAsync(da, 0)); CK(cudaFreeAsync(dw, 0)); CK(cudaFreeAsync(dy, 0));
    return 0;
}

__device__ __forceinline__ u64 lin_f(u64 c, const Src* s, int ns, u64 x) {
    for (int i = 0; i < ns; i++) c = fadd(c, fmul(s[i].k.a, s[i].p[gat(s[i], x)]));
    return c;
}
__global__ void k_limbs(u64 c, const Src* s, int ns, u64 n, int rb, int m, u64* const* out, u32* bad) {
    u64 x = ID;
    if (x >= n) return;
    i64 v = to_i(lin_f(c, s, ns, x));
    BAD(v < 0);
    for (int j = 0; j < m; j++) out[j][x] = j + 1 < m ? (u64)(v >> (rb * j)) & ((1ULL << rb) - 1) : of_i(v >> (rb * j));
}
// limb j of c + sum of terms into out[j]
extern "C" int g_limbs(u64 c, const Src* s, int ns, u64 n, int rb, int m, u64* const* out) {
    ring_need(4096);
    const Src* ds = (const Src*)scratch(s, ns * sizeof(Src));
    u64* const* o = (u64* const*)scratch(out, m * sizeof(u64*));
    k_limbs<<<GRID(n)>>>(c, ds, ns, n, rb, m, o, d_bad);
    return 0;
}
#define RUNL 64
// count the table row of each entry. rng >= 0: row 2^rng + v, v = column 1; else row = column 0,
// and column 1 must equal t1[row]. Runs of equal rows are added once.
__global__ void k_hist(u64 c0, const Src* s0, int n0, u64 c1, const Src* s1, int n1, int rng, const u64* t1, u64 rows, u64 n, u32* cnt, u32* bad) {
    u64 a = ID * RUNL;
    if (a >= n) return;
    u64 e = a + RUNL < n ? a + RUNL : n, last = ~0ULL;
    u32 run = 0;
    for (u64 x = a; x < e; x++) {
        u64 key, v = lin_f(c1, s1, n1, x);
        bool hit;
        if (rng >= 0) { hit = v < (1ULL << rng); key = (1ULL << rng) + v; }
        else { key = lin_f(c0, s0, n0, x); hit = key < rows && t1[key] == v; }
        if (!hit) { atomicAdd(bad, 1u); continue; }
        if (key != last) { if (run) atomicAdd(cnt + last, run); last = key; run = 0; }
        run++;
    }
    if (run) atomicAdd(cnt + last, run);
}
extern "C" int g_hist(u64 c0, const Src* s0, int n0, u64 c1, const Src* s1, int n1, int rng, const u64* t1, u64 rows, u64 n, u32* cnt) {
    ring_need(8192);
    const Src* a = n0 ? (const Src*)scratch(s0, n0 * sizeof(Src)) : nullptr;
    const Src* b = n1 ? (const Src*)scratch(s1, n1 * sizeof(Src)) : nullptr;
    u64 g = (n + RUNL - 1) / RUNL;
    k_hist<<<GRID(g)>>>(c0, a, n0, c1, b, n1, rng, t1, rows, n, cnt, d_bad);
    return 0;
}
__global__ void k_widen(const u32* a, u64* o, u64 n) { u64 i = ID; if (i < n) o[i] = a[i]; }
extern "C" int g_widen(const u32* a, u64* o, u64 n) { k_widen<<<GRID(n)>>>(a, o, n); return 0; }
