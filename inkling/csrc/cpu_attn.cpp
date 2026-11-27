// Decode attention over the host-RAM KV pool (bf16 K/V), AVX2 via -march=native auto-vectorization + OpenMP.
// Pool layout: [n_pages, n_visits, n_kv, page, head_dim] bf16, or int8 with fp32 scales [.., page]. Returns the partial (m, l, acc) for
// q [n_kv, R, head_dim] fp32 over the listed (page, lo, hi) ranges, to be merged with the GPU-side partials.
#include <torch/extension.h>
#include <omp.h>

#include <cmath>
#include <cstdlib>
#include <type_traits>
#include <cstring>
#include <limits>
#include <vector>

static inline float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Seg {
    int64_t pg;
    int lo, hi;
};

template <typename T>
static inline void load_row(const T* p, const float* s, size_t idx, int hd, float* f);
template <>
inline void load_row<uint16_t>(const uint16_t* p, const float*, size_t idx, int hd, float* f) {
    const uint16_t* r = p + idx * hd;
    for (int d = 0; d < hd; d++) f[d] = bf2f(r[d]);
}
template <>
inline void load_row<int8_t>(const int8_t* p, const float* s, size_t idx, int hd, float* f) {
    const int8_t* r = p + idx * hd;
    const float sc = s[idx];
    for (int d = 0; d < hd; d++) f[d] = static_cast<float>(r[d]) * sc;
}

#ifdef __AVX2__
#include <immintrin.h>

static inline __m256 cvt8(const int8_t* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// int8 K/V, R = 3 query rows (24 heads / 8 KV heads), head_dim 128: one key segment [lo, hi) of one KV head,
// AVX2. Integer -> float once per element, all three rows per load; scales applied per token (K) or folded
// into the probabilities (V). Updates (m, l, acc) for the 3 rows in place.
static void seg_i8_r3(const float* q, const int8_t* K, const int8_t* V, const float* Ks, const float* Vs, size_t row0,
                      int lo, int hi, float sc, float* m, float* l, float* acc) {
    constexpr int B = 64, HD = 128, R = 3;
    const float NEG = -std::numeric_limits<float>::infinity();
    alignas(32) float p[R][B], pv[R][B];
    for (int s0 = lo; s0 < hi; s0 += B) {
        const int n = std::min(B, hi - s0);
        for (int j = 0; j < n; j++) {
            const int8_t* kr = K + (row0 + s0 + j) * HD;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            for (int d = 0; d < HD; d += 8) {
                const __m256 kf = cvt8(kr + d);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), kf, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + HD + d), kf, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + 2 * HD + d), kf, a2);
            }
            const float ks = Ks[row0 + s0 + j] * sc;
            p[0][j] = hsum(a0) * ks;
            p[1][j] = hsum(a1) * ks;
            p[2][j] = hsum(a2) * ks;
        }
        for (int r = 0; r < R; r++) {
            float bm = NEG;
            for (int j = 0; j < n; j++) bm = std::max(bm, p[r][j]);
            const float nm = std::max(m[r], bm);
            const float c = (m[r] == NEG) ? 0.f : std::exp(m[r] - nm);
            m[r] = nm;
            float sum = 0.f;
            for (int j = 0; j < n; j++) {
                const float e = std::exp(p[r][j] - nm);
                sum += e;
                pv[r][j] = e * Vs[row0 + s0 + j];
            }
            l[r] = l[r] * c + sum;
            float* ar = acc + (size_t)r * HD;
            for (int d = 0; d < HD; d++) ar[d] *= c;
        }
        for (int d = 0; d < HD; d += 8) {
            __m256 a0 = _mm256_loadu_ps(acc + d), a1 = _mm256_loadu_ps(acc + HD + d),
                   a2 = _mm256_loadu_ps(acc + 2 * HD + d);
            for (int j = 0; j < n; j++) {
                const __m256 vf = cvt8(V + (row0 + s0 + j) * HD + d);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(pv[0][j]), vf, a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(pv[1][j]), vf, a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(pv[2][j]), vf, a2);
            }
            _mm256_storeu_ps(acc + d, a0);
            _mm256_storeu_ps(acc + HD + d, a1);
            _mm256_storeu_ps(acc + 2 * HD + d, a2);
        }
    }
}
#endif

static bool simd_on() {      // INKLING_CPU_SIMD=1: AVX2 int8 path (read once)
    static const bool on = [] { const char* e = std::getenv("INKLING_CPU_SIMD"); return e && e[0] == '1'; }();
    return on;
}

// Partial (m, l, acc) over `segs` for q [nkv, R, hd] fp32, written to om/ol/oa (om = -inf, ol = oa = 0 first).
template <typename KT>
static void attn_core(const float* qp, int nkv, int R, int hd, const KT* Kp, const KT* Vp, const float* Ksp,
                      const float* Vsp, int64_t nvis, int64_t P, int64_t gi, const std::vector<Seg>& segs, float sc,
                      float* pm, float* pl, float* pacc) {
    const int nseg = segs.size();
    const int ntask = nkv * nseg;
    const float NEG = -std::numeric_limits<float>::infinity();
    std::vector<float> M((size_t)ntask * R, NEG), L((size_t)ntask * R, 0.f), A((size_t)ntask * R * hd, 0.f);

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntask; t++) {
        const int h = t / nseg;
        const Seg sg = segs[t % nseg];
        const size_t row0 = (((size_t)sg.pg * nvis + gi) * nkv + h) * (size_t)P;  // row index of token 0
        const float* qh = qp + (size_t)h * R * hd;
        float* m = &M[(size_t)t * R];
        float* l = &L[(size_t)t * R];
        float* acc = &A[(size_t)t * R * hd];
#ifdef __AVX2__
        if constexpr (std::is_same_v<KT, int8_t>) {
            if (R == 3 && hd == 128 && simd_on()) {
                seg_i8_r3(qh, Kp, Vp, Ksp, Vsp, row0, sg.lo, sg.hi, sc, m, l, acc);
                continue;
            }
        }
#endif
        constexpr int B = 64;
        std::vector<float> logit((size_t)R * B), f(hd);
        for (int s0 = sg.lo; s0 < sg.hi; s0 += B) {
            const int n = std::min(B, sg.hi - s0);
            for (int j = 0; j < n; j++) {
                load_row<KT>(Kp, Ksp, row0 + s0 + j, hd, f.data());
                for (int r = 0; r < R; r++) {
                    const float* qr = qh + (size_t)r * hd;
                    float dot = 0.f;
                    for (int d = 0; d < hd; d++) dot += qr[d] * f[d];
                    logit[(size_t)r * B + j] = dot * sc;
                }
            }
            for (int r = 0; r < R; r++) {
                float bm = NEG;
                for (int j = 0; j < n; j++) bm = std::max(bm, logit[(size_t)r * B + j]);
                const float nm = std::max(m[r], bm);
                const float c = (m[r] == NEG) ? 0.f : std::exp(m[r] - nm);
                l[r] *= c;
                float* ar = acc + (size_t)r * hd;
                for (int d = 0; d < hd; d++) ar[d] *= c;
                m[r] = nm;
                for (int j = 0; j < n; j++) logit[(size_t)r * B + j] = std::exp(logit[(size_t)r * B + j] - nm);
            }
            for (int j = 0; j < n; j++) {
                load_row<KT>(Vp, Vsp, row0 + s0 + j, hd, f.data());
                for (int r = 0; r < R; r++) {
                    const float p = logit[(size_t)r * B + j];
                    l[r] += p;
                    float* ar = acc + (size_t)r * hd;
                    for (int d = 0; d < hd; d++) ar[d] += p * f[d];
                }
            }
        }
    }
    for (int h = 0; h < nkv; h++)
        for (int s = 0; s < nseg; s++) {
            const int t = h * nseg + s;
            for (int r = 0; r < R; r++) {
                const float m2 = M[(size_t)t * R + r];
                if (m2 == NEG) continue;
                float& m1 = pm[h * R + r];
                const float nm = std::max(m1, m2);
                const float c1 = (m1 == NEG) ? 0.f : std::exp(m1 - nm), c2 = std::exp(m2 - nm);
                pl[h * R + r] = pl[h * R + r] * c1 + L[(size_t)t * R + r] * c2;
                float* a1 = pacc + ((size_t)h * R + r) * hd;
                const float* a2 = &A[((size_t)t * R + r) * hd];
                for (int d = 0; d < hd; d++) a1[d] = a1[d] * c1 + a2[d] * c2;
                m1 = nm;
            }
        }
}

static void split_segs(std::vector<Seg>& segs, int64_t pg, int64_t lo, int64_t hi) {
    const int CH = 2048;
    for (; lo < hi; lo += CH) segs.push_back({pg, (int)lo, (int)std::min<int64_t>(lo + CH, hi)});
}

template <typename KT>
std::vector<torch::Tensor> attn_impl(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor Ks,
                                     torch::Tensor Vs, int64_t gi, torch::Tensor pages, double scale) {
    const int nkv = q.size(0), R = q.size(1), hd = q.size(2);
    TORCH_CHECK(K.size(2) == nkv && K.size(4) == hd);
    auto pa = pages.accessor<int64_t, 2>();
    std::vector<Seg> segs;
    for (int64_t i = 0; i < pages.size(0); i++) split_segs(segs, pa[i][0], pa[i][1], pa[i][2]);
    const float NEG = -std::numeric_limits<float>::infinity();
    auto om = torch::full({nkv, R}, NEG, torch::kFloat32);
    auto ol = torch::zeros({nkv, R}, torch::kFloat32);
    auto oa = torch::zeros({nkv, R, hd}, torch::kFloat32);
    attn_core<KT>(q.data_ptr<float>(), nkv, R, hd, reinterpret_cast<const KT*>(K.data_ptr()),
                  reinterpret_cast<const KT*>(V.data_ptr()), Ks.numel() ? Ks.data_ptr<float>() : nullptr,
                  Vs.numel() ? Vs.data_ptr<float>() : nullptr, K.size(1), K.size(3), gi, segs,
                  static_cast<float>(scale), om.data_ptr<float>(), ol.data_ptr<float>(), oa.data_ptr<float>());
    return {om, ol, oa};
}

// ---- host node for CUDA graphs --------------------------------------------------------------------------------
// A graph copies q and the GPU partial (m, l, acc) into pinned buffers, then a host node (cuLaunchHostFunc) runs
// host_fn: attention over this slot's host pages for positions [cap, pos - W + 1) merged in place into the
// buffers, which the graph copies back. Position and page table are read from pinned arrays at replay time, so
// one captured graph serves every position. No CUDA calls in here (host-node rule).
struct HostCtx {
    const void* K; const void* V; const float* Ks; const float* Vs; bool int8;
    int64_t nvis, P, gi, cap, W; int nkv, R, hd; float scale;
    float* q; float* m; float* l; float* acc;
    const int64_t* pos;     // pinned [1]: current decode position of the slot
    const int64_t* pages;   // pinned [max_pages]: the slot's page ids
};

static void host_fn(void* p) {
    const HostCtx& c = *static_cast<HostCtx*>(p);
    const int64_t a = c.cap, b = *c.pos - c.W + 1;
    if (b <= a) return;
    std::vector<Seg> segs;
    for (int64_t t = a; t < b;) {
        const int64_t j = t / c.P, off = t % c.P, n = std::min(b - t, c.P - off);
        split_segs(segs, c.pages[j], off, off + n);
        t += n;
    }
    const float NEG = -std::numeric_limits<float>::infinity();
    const size_t nr = (size_t)c.nkv * c.R;
    std::vector<float> om(nr, NEG), ol(nr, 0.f), oa(nr * c.hd, 0.f);
    if (c.int8)
        attn_core<int8_t>(c.q, c.nkv, c.R, c.hd, (const int8_t*)c.K, (const int8_t*)c.V, c.Ks, c.Vs, c.nvis, c.P,
                          c.gi, segs, c.scale, om.data(), ol.data(), oa.data());
    else
        attn_core<uint16_t>(c.q, c.nkv, c.R, c.hd, (const uint16_t*)c.K, (const uint16_t*)c.V, nullptr, nullptr,
                            c.nvis, c.P, c.gi, segs, c.scale, om.data(), ol.data(), oa.data());
    for (size_t r = 0; r < nr; r++) {           // merge the host partial into the GPU partial (in place)
        const float m2 = om[r];
        if (m2 == NEG) continue;
        const float m1 = c.m[r], nm = std::max(m1, m2);
        const float c1 = (m1 == NEG) ? 0.f : std::exp(m1 - nm), c2 = std::exp(m2 - nm);
        c.l[r] = c.l[r] * c1 + ol[r] * c2;
        for (int d = 0; d < c.hd; d++) c.acc[r * c.hd + d] = c.acc[r * c.hd + d] * c1 + oa[r * c.hd + d] * c2;
        c.m[r] = nm;
    }
}

int64_t host_ctx(torch::Tensor K, torch::Tensor V, torch::Tensor Ks, torch::Tensor Vs, int64_t gi, int64_t cap,
                 int64_t W, double scale, torch::Tensor q, torch::Tensor m, torch::Tensor l, torch::Tensor acc,
                 torch::Tensor pos, torch::Tensor pages) {
    for (auto* t : {&q, &m, &l, &acc}) TORCH_CHECK(t->dtype() == torch::kFloat32 && t->is_contiguous() && t->is_pinned());
    TORCH_CHECK(pos.dtype() == torch::kInt64 && pages.dtype() == torch::kInt64 && pages.is_contiguous());
    auto* c = new HostCtx();   // lives as long as the graphs that reference it (process lifetime)
    c->K = K.data_ptr(); c->V = V.data_ptr(); c->int8 = K.dtype() == torch::kInt8;
    c->Ks = c->int8 ? Ks.data_ptr<float>() : nullptr; c->Vs = c->int8 ? Vs.data_ptr<float>() : nullptr;
    c->nvis = K.size(1); c->P = K.size(3); c->gi = gi; c->cap = cap; c->W = W;
    c->nkv = q.size(0); c->R = q.size(1); c->hd = q.size(2); c->scale = (float)scale;
    c->q = q.data_ptr<float>(); c->m = m.data_ptr<float>(); c->l = l.data_ptr<float>(); c->acc = acc.data_ptr<float>();
    c->pos = pos.data_ptr<int64_t>(); c->pages = pages.data_ptr<int64_t>();
    return reinterpret_cast<int64_t>(c);
}

int64_t host_fn_ptr() { return reinterpret_cast<int64_t>(&host_fn); }

// run the host function directly (tests / eager use)
void host_run(int64_t ctx) { host_fn(reinterpret_cast<void*>(ctx)); }

std::vector<torch::Tensor> cpu_attn(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor Ks,
                                    torch::Tensor Vs, int64_t gi, torch::Tensor pages, double scale) {
    TORCH_CHECK(q.dtype() == torch::kFloat32 && q.is_contiguous());
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous());
    if (K.dtype() == torch::kInt8) {
        TORCH_CHECK(Ks.dtype() == torch::kFloat32 && Ks.is_contiguous() && Vs.is_contiguous());
        return attn_impl<int8_t>(q, K, V, Ks, Vs, gi, pages, scale);
    }
    TORCH_CHECK(K.dtype() == torch::kBFloat16);
    return attn_impl<uint16_t>(q, K, V, Ks, Vs, gi, pages, scale);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cpu_attn", &cpu_attn, "host-pool decode attention");
    m.def("host_ctx", &host_ctx, "context for the graph host node");
    m.def("host_fn_ptr", &host_fn_ptr, "address of the host node function");
    m.def("host_run", &host_run, "run the host node function now");
}
