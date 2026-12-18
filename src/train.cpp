#include "tokenizer.h"
#include "model.h"
#include <omp.h>
#include <memory>
#include <chrono>

void get_sample(const vector<int>& tokens, int T, vector<int>& x, vector<int>& y, mt19937& rng) {
    uniform_int_distribution<int> dist(0, (int)tokens.size() - T - 2);
    int start = dist(rng);
    x.assign(tokens.begin() + start,     tokens.begin() + start + T);
    y.assign(tokens.begin() + start + 1, tokens.begin() + start + T + 1);
}

float lr_at(int step, int total, int warmup, float lr_max, float lr_min) {
    if (step < warmup) return lr_max * (step + 1) / warmup;
    float p = (float)(step - warmup) / max(1, total - warmup);
    return lr_min + 0.5f * (lr_max - lr_min) * (1.f + cosf(3.14159265f * p));
}

int main() {
    openblas_set_num_threads(1);
    int n_rep = min(4, omp_get_max_threads());
    omp_set_num_threads(n_rep);

    const string dir = "dataset/saves/";

    Tokenizer tok;
    if (!tok.load(dir + "vocab.txt", dir + "merges.txt")) {
        cout << "falta el tokenizador: corre primero ./tokenization" << endl;
        return 1;
    }
    vector<int> tokens;
    if (!load_ids(dir + "tokens.bin", tokens)) {
        cout << "falta tokens.bin: corre primero ./tokenization" << endl;
        return 1;
    }
    cout << "vocabulario: " << tok.vocabulary.size() << "  tokens: " << tokens.size() << endl;

    int V = (int)tok.vocabulary.size(), d = D_MODEL, h = N_HEADS, n_layers = N_LAYERS, T = CONTEXT;
    int batch = 32, steps = 8000;

    mt19937 rng(1234);

    vector<unique_ptr<GPT>> reps;
    vector<vector<Param>> rparams(n_rep);
    for (int r = 0; r < n_rep; r++) {
        mt19937 rr(1234);
        reps.push_back(make_unique<GPT>(V, d, h, n_layers, T, rr));
        reps[r]->collect(rparams[r]);
    }

    Adam opt(rparams[0], 3e-3f);
    if (load_weights(dir + "weights.bin", opt.params)) cout << "pesos cargados" << endl;
    for (int r = 1; r < n_rep; r++) copy_weights(rparams[r], opt.params);
    cout << "hilos (nucleos fisicos): " << n_rep << endl;

    size_t split = tokens.size() * 9 / 10;
    vector<int> train_tokens(tokens.begin(), tokens.begin() + split);
    vector<int> val_tokens(tokens.begin() + split, tokens.end());

    vector<int> prompt = tok.encode("\n");
    vector<vector<int>> xs(batch), ys(batch);
    auto t0 = chrono::steady_clock::now();

    for (int step = 1; step <= steps; step++) {
        for (int b = 0; b < batch; b++) get_sample(train_tokens, T, xs[b], ys[b], rng);

        vector<float> losses(n_rep, 0.f);
        #pragma omp parallel for schedule(static) num_threads(n_rep)
        for (int r = 0; r < n_rep; r++) {
            for (int b = r; b < batch; b += n_rep) {
                const Tensor2D& logits = reps[r]->forward(xs[b]);
                losses[r] += reps[r]->loss_and_backward(logits, ys[b], 1.f / batch);
            }
        }

        for (int r = 1; r < n_rep; r++) add_grads(opt.params, rparams[r]);
        opt.lr = lr_at(step, steps, 200, 3e-3f, 3e-4f);
        opt.step();
        for (int r = 1; r < n_rep; r++) copy_weights(rparams[r], opt.params);

        if (step % 50 == 0) {
            float loss = accumulate(losses.begin(), losses.end(), 0.f) / batch;
            double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "step " << step << "  loss " << loss
                 << "  tokens/s " << (double)step * batch * T / secs << endl;
        }

        if (step % 500 == 0) {
            GPT& model = *reps[0];
            float vl = 0.f;
            for (int i = 0; i < 20; i++) {
                vector<int> x, y;
                get_sample(val_tokens, T, x, y, rng);
                vl += model.eval_loss(x, y);
            }
            cout << ">> val loss " << vl / 20 << endl;
            save_weights(dir + "weights.bin", opt.params);
            cout << tok.decode(generate(model, prompt, 150, 0.8f, rng)) << endl;
        }
    }
    return 0;
}

// g++ -std=c++17 -O3 -march=znver1 -mtune=znver1 -ffast-math -fno-math-errno -fopenmp src/train.cpp -o train -lopenblas
// OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores ./train