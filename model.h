#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <cstring>

#include <openblas/cblas.h>
using namespace std;

struct Tensor2D {
    int rows = 0, cols = 0;
    vector<float> data;

    Tensor2D() = default;
    Tensor2D(int r, int c, float val = 0.f) : rows(r), cols(c), data((size_t)r * c, val) {}

    void resize(int r, int c) {
        rows = r;
        cols = c;
        size_t n = (size_t)r * c;
        if (data.size() != n) data.resize(n);
    }

    void zero() {
        fill(data.begin(), data.end(), 0.f);
    }

    inline float& operator()(int r, int c) { return data[(size_t)r * cols + c]; }
    inline float operator()(int r, int c) const { return data[(size_t)r * cols + c]; }
    inline float* row(int r) { return data.data() + (size_t)r * cols; }
    inline const float* row(int r) const { return data.data() + (size_t)r * cols; }
};

struct Param {
    vector<float>* w;
    vector<float>* g;
    vector<float> m, v;
    Param(vector<float>* w, vector<float>* g) : w(w), g(g), m(w->size(), 0.f), v(w->size(), 0.f) {}
};

inline void addParam(vector<Param>& ps, vector<float>& w, vector<float>& g) {
    ps.emplace_back(&w, &g);
}
inline void addParam(vector<Param>& ps, Tensor2D& W, Tensor2D& dW) {
    ps.emplace_back(&W.data, &dW.data);
}

struct Adam {
    vector<Param> params;
    float lr, b1, b2, eps;
    int t = 0;

    Adam(vector<Param> p, float lr = 1e-3f, float b1 = 0.9f, float b2 = 0.999f, float eps = 1e-8f)
        : params(move(p)), lr(lr), b1(b1), b2(b2), eps(eps) {}

    void step(float max_norm = 1.f) {
        double sq = 0.0;
        for (const auto& p : params) {
            const float* g = p.g->data();
            size_t n = p.g->size();
            for (size_t i = 0; i < n; i++) sq += (double)g[i] * g[i];
        }
        float norm = sqrtf((float)sq);
        float k = norm > max_norm ? max_norm / norm : 1.f;

        t++;
        float c1 = 1.f - powf(b1, (float)t);
        float c2 = 1.f - powf(b2, (float)t);
        float inv_c1 = 1.f / c1;
        float inv_c2 = 1.f / c2;

        for (auto& p : params) {
            float* w = p.w->data();
            float* g = p.g->data();
            float* m = p.m.data();
            float* v = p.v.data();
            size_t n = p.w->size();

            for (size_t i = 0; i < n; i++) {
                float gi = g[i] * k;
                m[i] = b1 * m[i] + (1.f - b1) * gi;
                v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
                w[i] -= lr * (m[i] * inv_c1) / (sqrtf(v[i] * inv_c2) + eps);
                g[i] = 0.f;
            }
        }
    }
};

struct TensorUtils {
    static Tensor2D zeros(int r, int c) { return Tensor2D(r, c, 0.f); }

    static Tensor2D randomTensor(int r, int c, mt19937& rng, float stddev = 0.02f) {
        normal_distribution<float> dist(0.f, stddev);
        Tensor2D m(r, c);
        for (float& v : m.data) v = dist(rng);
        return m;
    }

    // C = alpha * op(A) * op(B) + beta * C
    static void gemm(const Tensor2D& A, const Tensor2D& B, Tensor2D& C,
                     bool tA = false, bool tB = false, float alpha = 1.f, float beta = 0.f) {
        int M = tA ? A.cols : A.rows;
        int K = tA ? A.rows : A.cols;
        int N = tB ? B.rows : B.cols;
        if (K != (tB ? B.cols : B.rows))
            throw invalid_argument("gemm: dimensiones incompatibles");

        C.resize(M, N);
        cblas_sgemm(CblasRowMajor,
                    tA ? CblasTrans : CblasNoTrans,
                    tB ? CblasTrans : CblasNoTrans,
                    M, N, K,
                    alpha, A.data.data(), A.cols,
                    B.data.data(), B.cols,
                    beta, C.data.data(), C.cols);
    }

    static void add(const Tensor2D& A, const Tensor2D& B, Tensor2D& C) {
        C.resize(A.rows, A.cols);
        size_t n = A.data.size();
        const float* a = A.data.data();
        const float* b = B.data.data();
        float* c = C.data.data();
        for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
    }
};

struct Embedding {
    int V, d;
    Tensor2D weight;
    Tensor2D grad;

    Embedding(int V, int d, unsigned seed = 42)
        : V(V), d(d), weight(V, d), grad(V, d, 0.f) {
        mt19937 rng(seed);
        normal_distribution<float> dist(0.f, 0.02f);
        for (float& w : weight.data) w = dist(rng);
    }

    void forward(const vector<int>& ids, Tensor2D& out, bool accumulate = false) const {
        int T = (int)ids.size();
        if (!accumulate) out.resize(T, d);

        for (int t = 0; t < T; t++) {
            int id = ids[t];
            if (id < 0 || id >= V) throw out_of_range("Embedding: id fuera del vocabulario");
            const float* src = weight.row(id);
            float* dst = out.row(t);
            if (!accumulate) {
                memcpy(dst, src, (size_t)d * sizeof(float));
            } else {
                for (int k = 0; k < d; k++) dst[k] += src[k];
            }
        }
    }

    void backward(const vector<int>& ids, const Tensor2D& grad_out) {
        int T = (int)ids.size();
        for (int t = 0; t < T; t++) {
            float* g = grad.row(ids[t]);
            const float* go = grad_out.row(t);
            for (int k = 0; k < d; k++) g[k] += go[k];
        }
    }

    void collect(vector<Param>& ps) { addParam(ps, weight, grad); }
};

struct MultiHeadSelfAttention {
    int d, h, d_k;
    float scale;
    Tensor2D Wqkv, dWqkv;   // d x 3d (Q, K, V fusionados)
    Tensor2D Wo, dWo;       // d x d

    // Caches y workspaces prealocados
    const Tensor2D* X_ptr = nullptr;
    Tensor2D QKV;           // T x 3d
    Tensor2D S;             // T x T
    vector<Tensor2D> A;     // h tensores de T x T
    Tensor2D concat;        // T x d
    Tensor2D out;           // T x d

    Tensor2D dConcat;       // T x d
    Tensor2D dQKV;          // T x 3d
    Tensor2D dA;            // T x T
    Tensor2D dS;            // T x T
    Tensor2D dX;            // T x d

    MultiHeadSelfAttention(int d, int h, mt19937& rng)
        : d(d), h(h), d_k(d / h), scale(1.f / sqrtf((float)(d / h))),
          Wqkv(TensorUtils::randomTensor(d, 3 * d, rng)),
          dWqkv(TensorUtils::zeros(d, 3 * d)),
          Wo(TensorUtils::randomTensor(d, d, rng)),
          dWo(TensorUtils::zeros(d, d)),
          A(h) {
        if (d % h != 0) throw invalid_argument("MHA: d debe ser divisible por h");
    }

    const Tensor2D& forward(const Tensor2D& X_in) {
        X_ptr = &X_in;
        int T = X_in.rows;

        // 1. QKV = X * Wqkv (1 solo GEMM para Q, K y V)
        QKV.resize(T, 3 * d);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    T, 3 * d, d, 1.f,
                    X_in.data.data(), d,
                    Wqkv.data.data(), 3 * d,
                    0.f, QKV.data.data(), 3 * d);

        S.resize(T, T);
        concat.resize(T, d);

        // 2. Atención por cabeza usando strides de BLAS (sin splitHeads / mergeHeads)
        for (int i = 0; i < h; i++) {
            A[i].resize(T, T);
            const float* Qi = QKV.data.data() + i * d_k;
            const float* Ki = QKV.data.data() + d + i * d_k;
            const float* Vi = QKV.data.data() + 2 * d + i * d_k;
            float* Oi       = concat.data.data() + i * d_k;

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        T, T, d_k, scale,
                        Qi, 3 * d, Ki, 3 * d,
                        0.f, S.data.data(), T);

            for (int r = 0; r < T; r++) {
                const float* s_row = S.row(r);
                float* a_row = A[i].row(r);

                float m = -INFINITY;
                for (int c = 0; c <= r; c++) m = max(m, s_row[c]);

                float sum = 0.f;
                for (int c = 0; c <= r; c++) {
                    a_row[c] = expf(s_row[c] - m);
                    sum += a_row[c];
                }
                float inv = 1.f / sum;
                for (int c = 0; c <= r; c++) a_row[c] *= inv;
                for (int c = r + 1; c < T; c++) a_row[c] = 0.f;
            }

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        T, d_k, T, 1.f,
                        A[i].data.data(), T, Vi, 3 * d,
                        0.f, Oi, d);
        }

        TensorUtils::gemm(concat, Wo, out);
        return out;
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        int T = dY.rows;

        // dWo += concat^T * dY
        TensorUtils::gemm(concat, dY, dWo, true, false, 1.f, 1.f);
        // dConcat = dY * Wo^T
        TensorUtils::gemm(dY, Wo, dConcat, false, true, 1.f, 0.f);

        dQKV.resize(T, 3 * d);
        dA.resize(T, T);
        dS.resize(T, T);

        for (int i = 0; i < h; i++) {
            const float* Qi  = QKV.data.data() + i * d_k;
            const float* Ki  = QKV.data.data() + d + i * d_k;
            const float* Vi  = QKV.data.data() + 2 * d + i * d_k;
            const float* dOi = dConcat.data.data() + i * d_k;

            float* dQi = dQKV.data.data() + i * d_k;
            float* dKi = dQKV.data.data() + d + i * d_k;
            float* dVi = dQKV.data.data() + 2 * d + i * d_k;

            // dA = dOi * Vi^T
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        T, T, d_k, 1.f,
                        dOi, d, Vi, 3 * d,
                        0.f, dA.data.data(), T);

            // dVi = A[i]^T * dOi
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        T, d_k, T, 1.f,
                        A[i].data.data(), T, dOi, d,
                        0.f, dVi, 3 * d);

            for (int r = 0; r < T; r++) {
                const float* a_row  = A[i].row(r);
                const float* da_row = dA.row(r);
                float* ds_row       = dS.row(r);

                float dot = 0.f;
                for (int c = 0; c <= r; c++) dot += da_row[c] * a_row[c];
                for (int c = 0; c <= r; c++) ds_row[c] = a_row[c] * (da_row[c] - dot) * scale;
                for (int c = r + 1; c < T; c++) ds_row[c] = 0.f;
            }

            // dQi = dS * Ki
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        T, d_k, T, 1.f,
                        dS.data.data(), T, Ki, 3 * d,
                        0.f, dQi, 3 * d);

            // dKi = dS^T * Qi
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        T, d_k, T, 1.f,
                        dS.data.data(), T, Qi, 3 * d,
                        0.f, dKi, 3 * d);
        }

        // dWqkv += X^T * dQKV
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    d, 3 * d, T, 1.f,
                    X_ptr->data.data(), d,
                    dQKV.data.data(), 3 * d,
                    1.f, dWqkv.data.data(), 3 * d);

        // dX = dQKV * Wqkv^T
        dX.resize(T, d);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    T, d, 3 * d, 1.f,
                    dQKV.data.data(), 3 * d,
                    Wqkv.data.data(), 3 * d,
                    0.f, dX.data.data(), d);

        return dX;
    }

    void collect(vector<Param>& ps) {
        addParam(ps, Wqkv, dWqkv);
        addParam(ps, Wo, dWo);
    }
};

struct Normalization {
    int d;
    float epsilon;
    vector<float> gamma, beta;
    vector<float> dgamma, dbeta;

    Tensor2D xhat;
    vector<float> inv_std;
    Tensor2D out;
    Tensor2D dX;
    vector<float> dxhat;

    Normalization(int d, float epsilon = 1e-5f)
        : d(d), epsilon(epsilon),
          gamma(d, 1.f), beta(d, 0.f), dgamma(d, 0.f), dbeta(d, 0.f), dxhat(d) {}

    const Tensor2D& forward(const Tensor2D& X) {
        int T = X.rows;
        xhat.resize(T, d);
        out.resize(T, d);
        if ((int)inv_std.size() != T) inv_std.resize(T);

        for (int t = 0; t < T; t++) {
            const float* x = X.row(t);
            float* xh = xhat.row(t);
            float* y = out.row(t);

            float mu = 0.f;
            for (int i = 0; i < d; i++) mu += x[i];
            mu /= d;

            float var = 0.f;
            for (int i = 0; i < d; i++) {
                float diff = x[i] - mu;
                var += diff * diff;
            }
            var /= d;

            float istd = 1.f / sqrtf(var + epsilon);
            inv_std[t] = istd;
            for (int i = 0; i < d; i++) {
                xh[i] = (x[i] - mu) * istd;
                y[i] = gamma[i] * xh[i] + beta[i];
            }
        }
        return out;
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        int T = dY.rows;
        dX.resize(T, d);

        for (int t = 0; t < T; t++) {
            const float* dy = dY.row(t);
            const float* xh = xhat.row(t);
            float* dx = dX.row(t);

            float sum_dxh = 0.f, sum_dxh_xh = 0.f;
            for (int i = 0; i < d; i++) {
                dgamma[i] += dy[i] * xh[i];
                dbeta[i]  += dy[i];

                float dxh = dy[i] * gamma[i];
                dxhat[i] = dxh;
                sum_dxh += dxh;
                sum_dxh_xh += dxh * xh[i];
            }

            float istd = inv_std[t];
            float inv_d = 1.f / d;
            for (int i = 0; i < d; i++) {
                dx[i] = istd * (dxhat[i] - sum_dxh * inv_d - xh[i] * sum_dxh_xh * inv_d);
            }
        }
        return dX;
    }

    void collect(vector<Param>& ps) {
        addParam(ps, gamma, dgamma);
        addParam(ps, beta, dbeta);
    }
};

struct Linear {
    int in, out_dim;
    Tensor2D W, dW;
    vector<float> b, db;

    const Tensor2D* X_ptr = nullptr;
    Tensor2D out;
    Tensor2D dX;

    Linear(int in, int out_dim, mt19937& rng)
        : in(in), out_dim(out_dim),
          W(TensorUtils::randomTensor(in, out_dim, rng)),
          dW(TensorUtils::zeros(in, out_dim)),
          b(out_dim, 0.f), db(out_dim, 0.f) {}

    const Tensor2D& forward(const Tensor2D& X_in) {
        X_ptr = &X_in;
        TensorUtils::gemm(X_in, W, out);
        for (int t = 0; t < out.rows; t++) {
            float* row = out.row(t);
            for (int j = 0; j < out_dim; j++) row[j] += b[j];
        }
        return out;
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        TensorUtils::gemm(*X_ptr, dY, dW, true, false, 1.f, 1.f);
        for (int t = 0; t < dY.rows; t++) {
            const float* row = dY.row(t);
            for (int j = 0; j < out_dim; j++) db[j] += row[j];
        }
        TensorUtils::gemm(dY, W, dX, false, true, 1.f, 0.f);
        return dX;
    }

    void collect(vector<Param>& ps) {
        addParam(ps, W, dW);
        addParam(ps, b, db);
    }
};

struct ReLU {
    const Tensor2D* X_ptr = nullptr;
    Tensor2D out;
    Tensor2D dX;

    const Tensor2D& forward(const Tensor2D& X_in) {
        X_ptr = &X_in;
        out.resize(X_in.rows, X_in.cols);
        size_t n = X_in.data.size();
        const float* x = X_in.data.data();
        float* y = out.data.data();
        for (size_t i = 0; i < n; i++) y[i] = x[i] > 0.f ? x[i] : 0.f;
        return out;
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        dX.resize(dY.rows, dY.cols);
        size_t n = dY.data.size();
        const float* x = X_ptr->data.data();
        const float* dy = dY.data.data();
        float* dx = dX.data.data();
        for (size_t i = 0; i < n; i++) dx[i] = x[i] > 0.f ? dy[i] : 0.f;
        return dX;
    }
};

struct FeedForwardNetwork {
    Linear fc1, fc2;
    ReLU act;

    FeedForwardNetwork(int d, mt19937& rng, int expansion = 4)
        : fc1(d, expansion * d, rng), fc2(expansion * d, d, rng) {}

    const Tensor2D& forward(const Tensor2D& X) {
        return fc2.forward(act.forward(fc1.forward(X)));
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        return fc1.backward(act.backward(fc2.backward(dY)));
    }

    void collect(vector<Param>& ps) {
        fc1.collect(ps);
        fc2.collect(ps);
    }
};

struct TransformerBlock {
    Normalization ln1, ln2;
    MultiHeadSelfAttention mha;
    FeedForwardNetwork ffn;

    Tensor2D h, y;
    Tensor2D dh, dX;

    TransformerBlock(int d, int h_heads, mt19937& rng)
        : ln1(d), ln2(d), mha(d, h_heads, rng), ffn(d, rng) {}

    const Tensor2D& forward(const Tensor2D& X) {
        TensorUtils::add(X, mha.forward(ln1.forward(X)), h);
        TensorUtils::add(h, ffn.forward(ln2.forward(h)), y);
        return y;
    }

    const Tensor2D& backward(const Tensor2D& dY) {
        TensorUtils::add(dY, ln2.backward(ffn.backward(dY)), dh);
        TensorUtils::add(dh, ln1.backward(mha.backward(dh)), dX);
        return dX;
    }

    void collect(vector<Param>& ps) {
        ln1.collect(ps);
        ln2.collect(ps);
        mha.collect(ps);
        ffn.collect(ps);
    }
};

// Fusión de Softmax + CrossEntropyLoss sin copias intermedias
inline float fused_ce_loss_and_grad(const Tensor2D& logits, const vector<int>& targets, Tensor2D& dlogits, float grad_scale) {
    int T = logits.rows;
    int V = logits.cols;
    dlogits.resize(T, V);

    float total_loss = 0.f;
    float scale = grad_scale / T;

    for (int t = 0; t < T; t++) {
        const float* z = logits.row(t);
        float* dz = dlogits.row(t);

        float m = -INFINITY;
        for (int v = 0; v < V; v++) m = max(m, z[v]);

        float sum = 0.f;
        for (int v = 0; v < V; v++) {
            dz[v] = expf(z[v] - m);
            sum += dz[v];
        }
        float inv_sum = 1.f / sum;
        for (int v = 0; v < V; v++) dz[v] *= inv_sum;

        int tgt = targets[t];
        total_loss -= logf(dz[tgt] + 1e-12f);
        dz[tgt] -= 1.f;
        for (int v = 0; v < V; v++) dz[v] *= scale;
    }
    return total_loss / T;
}

struct GPT {
    int V, d, T_max, n_layers;
    Embedding tok, pos;
    vector<TransformerBlock> blocks;
    Normalization ln_f;
    Linear head;

    Tensor2D X_emb;
    Tensor2D dlogits;
    vector<int> last_ids, last_pos;

    GPT(int V, int d, int h, int n_layers, int T_max, mt19937& rng)
        : V(V), d(d), T_max(T_max), n_layers(n_layers),
          tok(V, d, 42), pos(T_max, d, 43), ln_f(d), head(d, V, rng) {
        blocks.reserve(n_layers);
        for (int i = 0; i < n_layers; i++) blocks.emplace_back(d, h, rng);
    }

    const Tensor2D& forward(const vector<int>& ids) {
        int T = (int)ids.size();
        if (T == 0 || T > T_max) throw invalid_argument("GPT: largo de contexto invalido");

        last_ids = ids;
        last_pos.resize(T);
        iota(last_pos.begin(), last_pos.end(), 0);

        tok.forward(last_ids, X_emb, false);
        pos.forward(last_pos, X_emb, true);

        const Tensor2D* cur = &X_emb;
        for (auto& b : blocks) cur = &b.forward(*cur);
        cur = &ln_f.forward(*cur);
        return head.forward(*cur);
    }

    float eval_loss(const vector<int>& ids, const vector<int>& targets) {
        const Tensor2D& logits = forward(ids);
        int T = logits.rows;
        float total_loss = 0.f;

        for (int t = 0; t < T; t++) {
            const float* z = logits.row(t);
            float m = -INFINITY;
            for (int v = 0; v < V; v++) m = max(m, z[v]);

            float sum = 0.f;
            for (int v = 0; v < V; v++) sum += expf(z[v] - m);

            float log_prob = (z[targets[t]] - m) - logf(sum);
            total_loss -= log_prob;
        }
        return total_loss / T;
    }

    float loss_and_backward(const Tensor2D& logits, const vector<int>& targets, float grad_scale = 1.f) {
        float loss = fused_ce_loss_and_grad(logits, targets, dlogits, grad_scale);

        const Tensor2D* dX = &head.backward(dlogits);
        dX = &ln_f.backward(*dX);
        for (int i = n_layers - 1; i >= 0; i--) dX = &blocks[i].backward(*dX);

        tok.backward(last_ids, *dX);
        pos.backward(last_pos, *dX);
        return loss;
    }

    void collect(vector<Param>& ps) {
        tok.collect(ps);
        pos.collect(ps);
        for (auto& b : blocks) b.collect(ps);
        ln_f.collect(ps);
        head.collect(ps);
    }
};

inline constexpr int D_MODEL = 128, N_HEADS = 4, N_LAYERS = 4, CONTEXT = 256;

inline int sample_token(const float* logits, int V, float temperature, mt19937& rng, int top_k = 0) {
    if (temperature <= 1e-6f) {
        return (int)distance(logits, max_element(logits, logits + V));
    }

    vector<float> z(logits, logits + V);
    if (top_k > 0 && top_k < V) {
        vector<float> sorted = z;
        nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), greater<float>());
        float thr = sorted[top_k - 1];
        for (float& v : z) if (v < thr) v = -INFINITY;
    }
    float m = *max_element(z.begin(), z.end());
    vector<float> w(V);
    for (int i = 0; i < V; i++) w[i] = expf((z[i] - m) / temperature);
    discrete_distribution<int> dist(w.begin(), w.end());
    return dist(rng);
}

inline vector<int> generate(GPT& model, vector<int> ids, int n_new, float temperature, mt19937& rng, int top_k = 0) {
    for (int i = 0; i < n_new; i++) {
        int start = max(0, (int)ids.size() - model.T_max);
        vector<int> ctx(ids.begin() + start, ids.end());
        const Tensor2D& logits = model.forward(ctx);
        ids.push_back(sample_token(logits.row(logits.rows - 1), model.V, temperature, rng, top_k));
    }
    return ids;
}

inline void save_weights(const string& path, vector<Param>& ps) {
    ofstream f(path, ios::binary);
    for (auto& p : ps)
        f.write(reinterpret_cast<const char*>(p.w->data()), p.w->size() * sizeof(float));
}

inline bool load_weights(const string& path, vector<Param>& ps) {
    ifstream f(path, ios::binary | ios::ate);
    if (!f.is_open()) return false;
    size_t expected = 0;
    for (auto& p : ps) expected += p.w->size() * sizeof(float);
    if ((size_t)f.tellg() != expected) {
        cout << "weights.bin no coincide con este modelo, se ignora" << endl;
        return false;
    }
    f.seekg(0);
    for (auto& p : ps)
        f.read(reinterpret_cast<char*>(p.w->data()), p.w->size() * sizeof(float));
    return true;
}

inline void copy_weights(vector<Param>& dst, vector<Param>& src) {
    for (size_t i = 0; i < dst.size(); i++) *dst[i].w = *src[i].w;
}

inline void add_grads(vector<Param>& dst, vector<Param>& src) {
    for (size_t i = 0; i < dst.size(); i++) {
        float* d = dst[i].g->data();
        float* s = src[i].g->data();
        size_t n = dst[i].g->size();
        for (size_t j = 0; j < n; j++) {
            d[j] += s[j];
            s[j] = 0.f;
        }
    }
}