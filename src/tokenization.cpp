#include "tokenizer.h"
#include <filesystem>

struct WordEntry {
    vector<int> symbols;
    int freq;
};

bool load_text(const string& path, string& text) {
    ifstream file(path, ios::binary);
    if (!file.is_open()) return false;
    stringstream buffer;
    buffer << file.rdbuf();
    text = buffer.str();
    return true;
}

unordered_map<string, int> pretokenize(const string& text) {
    unordered_map<string, int> word_freq;
    word_freq.reserve(65536);

    string cur;
    for (char c : text) {
        bool ws = (c == ' ' || c == '\n');
        if (ws && !cur.empty() && cur.back() != ' ' && cur.back() != '\n') {
            word_freq[cur]++;
            cur.clear();
        }
        cur += c;
    }
    if (!cur.empty()) word_freq[cur]++;
    return word_freq;
}

void build_initial_vocab(const unordered_map<string, int>& word_freq,
                         vector<WordEntry>& words,
                         vector<string>& vocabulary) {
    vocabulary.clear();
    vocabulary.reserve(4300);
    for (int b = 0; b < 256; b++) vocabulary.push_back(string(1, (char)b));

    words.clear();
    words.reserve(word_freq.size());
    for (const auto& [w, f] : word_freq) {
        vector<int> syms;
        syms.reserve(w.size());
        for (unsigned char c : w) syms.push_back((int)c);
        words.push_back({move(syms), f});
    }
    cout << "palabras unicas: " << words.size() << endl;
    cout << "vocabulario inicial: " << vocabulary.size() << endl;
}

vector<pair<string, string>> BPE(vector<WordEntry>& words, vector<string>& vocabulary, int num_merges) {
    vector<pair<string, string>> merges;
    merges.reserve(num_merges);

    unordered_map<uint64_t, long long> pair_freq;
    unordered_map<uint64_t, vector<int>> pair_words;
    pair_freq.reserve(65536);
    pair_words.reserve(65536);

    auto update_word_pairs = [&](int w_idx, long long delta, bool add_index) {
        const auto& syms = words[w_idx].symbols;
        for (size_t i = 0; i + 1 < syms.size(); i++) {
            uint64_t p = pack_pair(syms[i], syms[i + 1]);
            pair_freq[p] += delta;
            if (add_index) pair_words[p].push_back(w_idx);
        }
    };

    for (int idx = 0; idx < (int)words.size(); idx++) {
        update_word_pairs(idx, words[idx].freq, true);
    }

    for (int it = 0; it < num_merges; it++) {
        uint64_t best_pair = 0;
        long long best_count = 0;

        for (auto it_pf = pair_freq.begin(); it_pf != pair_freq.end(); ) {
            if (it_pf->second <= 0) {
                pair_words.erase(it_pf->first);
                it_pf = pair_freq.erase(it_pf);
            } else {
                if (it_pf->second > best_count) {
                    best_count = it_pf->second;
                    best_pair = it_pf->first;
                }
                ++it_pf;
            }
        }

        if (best_count < 2) break;

        int a = int(best_pair >> 32);
        int b = int(uint32_t(best_pair));
        int new_id = (int)vocabulary.size();

        string tok_a = vocabulary[a];
        string tok_b = vocabulary[b];
        vocabulary.push_back(tok_a + tok_b);
        merges.push_back({tok_a, tok_b});

        auto& candidates = pair_words[best_pair];
        sort(candidates.begin(), candidates.end());
        candidates.erase(unique(candidates.begin(), candidates.end()), candidates.end());

        for (int w_idx : candidates) {
            auto& syms = words[w_idx].symbols;
            bool has_pair = false;
            for (size_t i = 0; i + 1 < syms.size(); i++) {
                if (syms[i] == a && syms[i + 1] == b) {
                    has_pair = true;
                    break;
                }
            }
            if (!has_pair) continue;

            update_word_pairs(w_idx, -words[w_idx].freq, false);

            size_t write = 0;
            for (size_t read = 0; read < syms.size(); ) {
                if (read + 1 < syms.size() && syms[read] == a && syms[read + 1] == b) {
                    syms[write++] = new_id;
                    read += 2;
                } else {
                    syms[write++] = syms[read++];
                }
            }
            syms.resize(write);

            update_word_pairs(w_idx, +words[w_idx].freq, true);
        }

        pair_freq.erase(best_pair);
        pair_words.erase(best_pair);

        if (it % 250 == 0) {
            cout << "merge " << it << ": '" << escape_token(tok_a) << "' + '" << escape_token(tok_b)
                 << "' (" << best_count << " veces)" << endl;
        }
    }
    return merges;
}

string sample_corpus(const string& text, size_t total, size_t chunk) {
    if (text.size() <= total) return text;
    string out;
    out.reserve(total + 1024);
    size_t n = total / chunk;
    size_t stride = text.size() / n;
    for (size_t i = 0; i < n; i++) out += text.substr(i * stride, chunk) + "\n";
    return out;
}

int main() {
    omp_set_num_threads(4);
    filesystem::create_directories("dataset/saves");

    const string dataset_path = "dataset/dataset_entrenamiento.txt";
    const string vocab_path   = "dataset/saves/vocab.txt";
    const string merges_path  = "dataset/saves/merges.txt";

    string text;
    if (!load_text(dataset_path, text)) {
        cout << "error en abrir el archivo '" << dataset_path << "'." << endl;
        return 1;
    }
    cout << "dataset cargado: " << text.size() / 1e6 << " MB" << endl;

    Tokenizer tok;
    if (tok.load(vocab_path, merges_path)) {
        cout << "tokenizador cargado: " << tok.vocabulary.size() << " tokens, "
             << tok.merges.size() << " merges" << endl;
    } else {
        cout << "no hay tokenizador guardado, entrenando BPE..." << endl;
        string bpe_text = sample_corpus(text, 5'000'000, 100'000);
        vector<WordEntry> words;
        auto word_freq = pretokenize(bpe_text);
        build_initial_vocab(word_freq, words, tok.vocabulary);
        tok.merges = BPE(words, tok.vocabulary, 4000);
        cout << "tamano del vocabulario: " << tok.vocabulary.size() << endl;
    }

    if (ensure_all_bytes(tok.vocabulary)) {
        cout << "se agregaron bytes faltantes. vocabulario: " << tok.vocabulary.size() << endl;
    }
    tok.build_tables();
    if (!tok.save(vocab_path, merges_path)) {
        cout << "error al guardar el tokenizador." << endl;
    }

    string sample = text.substr(0, min<size_t>(200, text.size()));
    cout << (tok.decode(tok.encode(sample)) == sample ? "roundtrip OK" : "roundtrip FALLO") << endl;

    cout << "tokenizando el dataset completo en paralelo..." << endl;
    vector<int> all = tok.encode(text);
    cout << "tokens: " << all.size()
         << "  ratio de compresion: " << (double)text.size() / all.size() << endl;

    if (save_ids("dataset/saves/tokens.bin", all)) cout << "tokens.bin guardado." << endl;
    else cout << "error al guardar tokens.bin" << endl;

    return 0;
}

// g++ -std=c++17 -O3 -march=znver1 -fopenmp src/tokenization.cpp -o tokenization && ./tokenization
// ./tokenization