// Decode attention over the host-RAM KV pool (bf16 K/V), AVX2 via -march=native auto-vectorization + OpenMP.
// Pool layout: [n_pages, n_visits, n_kv, page, head_dim] bf16, or int8 with fp32 scales [.., page]. Returns the partial (m, l, acc) for
// q [n_kv, R, head_dim] fp32 over the listed (page, lo, hi) ranges, to be merged with the GPU-side partials.
#include <torch/extension.h>
#include <omp.h>

#include <cmath>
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

template <typename KT>
std::vector<torch::Tensor> attn_impl(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor Ks,
                                     torch::Tensor Vs, int64_t gi, torch::Tensor pages, double scale) {
    const int nkv = q.size(0), R = q.size(1), hd = q.size(2);
    const int64_t nvis = K.size(1), P = K.size(3);
    TORCH_CHECK(K.size(2) == nkv && K.size(4) == hd);
    auto pa = pages.accessor<int64_t, 2>();
    const int CH = 2048;
    std::vector<Seg> segs;
    for (int64_t i = 0; i < pages.size(0); i++)
        for (int64_t lo = pa[i][1]; lo < pa[i][2]; lo += CH)
            segs.push_back({pa[i][0], (int)lo, (int)std::min<int64_t>(lo + CH, pa[i][2])});
    const int nseg = segs.size();
    const int ntask = nkv * nseg;
    const float NEG = -std::numeric_limits<float>::infinity();
    std::vector<float> M((size_t)ntask * R, NEG), L((size_t)ntask * R, 0.f), A((size_t)ntask * R * hd, 0.f);
    const KT* Kp = reinterpret_cast<const KT*>(K.data_ptr());
    const KT* Vp = reinterpret_cast<const KT*>(V.data_ptr());
    const float* Ksp = Ks.numel() ? Ks.data_ptr<float>() : nullptr;
    const float* Vsp = Vs.numel() ? Vs.data_ptr<float>() : nullptr;
    const float* qp = q.data_ptr<float>();
    const float sc = static_cast<float>(scale);

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntask; t++) {
        const int h = t / nseg;
        const Seg sg = segs[t % nseg];
        const size_t row0 = (((size_t)sg.pg * nvis + gi) * nkv + h) * (size_t)P;  // row index of token 0
        const float* qh = qp + (size_t)h * R * hd;
        float* m = &M[(size_t)t * R];
        float* l = &L[(size_t)t * R];
        float* acc = &A[(size_t)t * R * hd];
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
    auto om = torch::full({nkv, R}, NEG, torch::kFloat32);
    auto ol = torch::zeros({nkv, R}, torch::kFloat32);
    auto oa = torch::zeros({nkv, R, hd}, torch::kFloat32);
    float* pm = om.data_ptr<float>();
    float* pl = ol.data_ptr<float>();
    float* pacc = oa.data_ptr<float>();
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
    return {om, ol, oa};
}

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("cpu_attn", &cpu_attn, "host-pool decode attention"); }
