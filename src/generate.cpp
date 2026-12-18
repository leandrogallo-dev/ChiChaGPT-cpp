#include "tokenizer.h"
#include "model.h"

int main() {
    openblas_set_num_threads(2);
    const string dir = "dataset/saves/";

    Tokenizer tok;
    if (!tok.load(dir + "vocab.txt", dir + "merges.txt")) {
        cout << "falta el tokenizador: corre primero ./tokenization" << endl;
        return 1;
    }

    mt19937 rng(random_device{}());
    GPT model((int)tok.vocabulary.size(), D_MODEL, N_HEADS, N_LAYERS, CONTEXT, rng);

    vector<Param> ps;
    model.collect(ps);
    if (!load_weights(dir + "weights.bin", ps)) {
        cout << "falta weights.bin: entrena primero con ./train" << endl;
        return 1;
    }

    float temperature = 0.6f;
    int n_new = 200, top_k = 20;

    cout << "escribe un texto y Enter (linea vacia para salir)" << endl;
    string line;
    while (true) {
        cout << "\n> ";
        if (!getline(cin, line) || line.empty()) break;

        string prompt = "<|user|>\n" + line + "\n<|assistant|>\n";

        try {
            vector<int> prompt_ids = tok.encode(prompt);
            vector<int> output_ids = generate(model, prompt_ids, n_new, temperature, rng, top_k);

            vector<int> reply_ids(output_ids.begin() + prompt_ids.size(), output_ids.end());
            string reply = tok.decode(reply_ids);

            size_t end_pos = reply.find("<|endoftext|>");
            if (end_pos != string::npos) reply = reply.substr(0, end_pos);

            size_t next_user = reply.find("<|user|>");
            if (next_user != string::npos) reply = reply.substr(0, next_user);

            cout << reply << endl;
        } catch (const out_of_range&) {
            cout << "el texto tiene caracteres que el modelo no conoce" << endl;
        }
    }
    return 0;
}

// g++ -std=c++17 -O3 -march=znver1 -mtune=znver1 -fopenmp src/generate.cpp -o generate -lopenblas && ./generate
// ./generate