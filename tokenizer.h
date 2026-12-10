#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <utility>
#include <cstdint>
#include <unordered_map>
#include <climits>
#include <algorithm>
#include <omp.h>

using namespace std;

inline uint64_t pack_pair(int a, int b) {
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}

inline bool ensure_all_bytes(vector<string>& vocabulary) {
    set<string> have(vocabulary.begin(), vocabulary.end());
    bool changed = false;
    for (int b = 0; b < 256; b++) {
        string s(1, (char)b);
        if (!have.count(s)) {
            vocabulary.push_back(s);
            changed = true;
        }
    }
    return changed;
}

inline string escape_token(const string& s) {
    string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\\')      out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else                out += (char)c;
    }
    return out;
}

inline string unescape_token(const string& s) {
    string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            i++;
            if (s[i] == 'n')       out += '\n';
            else if (s[i] == 'r')  out += '\r';
            else if (s[i] == 't')  out += '\t';
            else                   out += s[i];
        } else {
            out += s[i];
        }
    }
    return out;
}

inline bool save_ids(const string& path, const vector<int>& ids) {
    ofstream f(path, ios::binary);
    if (!f.is_open()) return false;
    vector<uint16_t> buf(ids.size());
    for (size_t i = 0; i < ids.size(); i++) buf[i] = static_cast<uint16_t>(ids[i]);
    f.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(uint16_t));
    return (bool)f;
}

inline bool load_ids(const string& path, vector<int>& ids) {
    ifstream f(path, ios::binary | ios::ate);
    if (!f.is_open()) return false;
    size_t bytes = (size_t)f.tellg();
    f.seekg(0);
    size_t n = bytes / sizeof(uint16_t);
    vector<uint16_t> buf(n);
    if (!f.read(reinterpret_cast<char*>(buf.data()), n * sizeof(uint16_t))) return false;
    ids.resize(n);
    for (size_t i = 0; i < n; i++) ids[i] = buf[i];
    return true;
}

struct Tokenizer {
    vector<string> vocabulary;
    vector<pair<string, string>> merges;
    unordered_map<string, int> token_to_id;
    int byte_to_id[256];
    unordered_map<uint64_t, int> merge_rank;
    unordered_map<uint64_t, int> merge_to_id;

    void build_tables() {
        token_to_id.clear();
        merge_rank.clear();
        merge_to_id.clear();

        token_to_id.reserve(vocabulary.size() * 2);
        for (size_t i = 0; i < vocabulary.size(); i++) {
            token_to_id[vocabulary[i]] = (int)i;
        }
        for (int b = 0; b < 256; b++) {
            string s(1, (char)b);
            auto it = token_to_id.find(s);
            byte_to_id[b] = (it != token_to_id.end()) ? it->second : -1;
        }

        merge_rank.reserve(merges.size() * 2);
        merge_to_id.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); i++) {
            auto ita = token_to_id.find(merges[i].first);
            auto itb = token_to_id.find(merges[i].second);
            auto itab = token_to_id.find(merges[i].first + merges[i].second);
            if (ita != token_to_id.end() && itb != token_to_id.end() && itab != token_to_id.end()) {
                uint64_t key = pack_pair(ita->second, itb->second);
                merge_rank[key] = (int)i;
                merge_to_id[key] = itab->second;
            }
        }
    }

    bool save(const string& vocab_path, const string& merges_path) const {
        ofstream vf(vocab_path);
        ofstream mf(merges_path);
        if (!vf.is_open() || !mf.is_open()) return false;

        for (const string& t : vocabulary)
            vf << escape_token(t) << '\n';
        for (const auto& m : merges)
            mf << escape_token(m.first) << '\t' << escape_token(m.second) << '\n';
        return true;
    }

    bool load(const string& vocab_path, const string& merges_path) {
        ifstream vf(vocab_path);
        ifstream mf(merges_path);
        if (!vf.is_open() || !mf.is_open()) return false;

        vocabulary.clear();
        merges.clear();

        string line;
        while (getline(vf, line))
            vocabulary.push_back(unescape_token(line));

        while (getline(mf, line)) {
            size_t tab = line.find('\t');
            if (tab == string::npos) continue;
            merges.push_back({unescape_token(line.substr(0, tab)), unescape_token(line.substr(tab + 1))});
        }
        build_tables();
        return true;
    }

    const vector<int>& encode_piece(const string& piece, unordered_map<string, vector<int>>& cache) const {
        auto it = cache.find(piece);
        if (it != cache.end()) return it->second;

        vector<int> w;
        w.reserve(piece.size());
        for (unsigned char c : piece) {
            int id = byte_to_id[c];
            if (id < 0) throw out_of_range("Byte desconocido en vocabulario");
            w.push_back(id);
        }

        while (w.size() > 1) {
            int best_rank = INT_MAX;
            uint64_t best_key = 0;

            for (size_t i = 0; i + 1 < w.size(); i++) {
                uint64_t key = pack_pair(w[i], w[i + 1]);
                auto r = merge_rank.find(key);
                if (r != merge_rank.end() && r->second < best_rank) {
                    best_rank = r->second;
                    best_key = key;
                }
            }
            if (best_rank == INT_MAX) break;

            int merged_id = merge_to_id.at(best_key);
            int a = int(best_key >> 32);
            int b = int(uint32_t(best_key));

            size_t write = 0;
            for (size_t read = 0; read < w.size(); ) {
                if (read + 1 < w.size() && w[read] == a && w[read + 1] == b) {
                    w[write++] = merged_id;
                    read += 2;
                } else {
                    w[write++] = w[read++];
                }
            }
            w.resize(write);
        }

        return cache.emplace(piece, move(w)).first->second;
    }

    vector<int> encode_range(const string& text, size_t start, size_t end,
                             unordered_map<string, vector<int>>& cache) const {
        vector<int> ids;
        ids.reserve((end - start) / 2);

        string cur;
        for (size_t i = start; i < end; i++) {
            char c = text[i];
            bool ws = (c == ' ' || c == '\n');
            if (ws && !cur.empty() && cur.back() != ' ' && cur.back() != '\n') {
                const auto& pids = encode_piece(cur, cache);
                ids.insert(ids.end(), pids.begin(), pids.end());
                cur.clear();
            }
            cur += c;
        }
        if (!cur.empty()) {
            const auto& pids = encode_piece(cur, cache);
            ids.insert(ids.end(), pids.begin(), pids.end());
        }
        return ids;
    }

    vector<int> encode(const string& text) const {
        if (text.empty()) return {};

        // Textos cortos (prompts/validación): un solo hilo sin overhead de OpenMP
        if (text.size() < 250'000) {
            unordered_map<string, vector<int>> cache;
            return encode_range(text, 0, text.size(), cache);
        }

        // Corpus grande: dividir en bloques de ~1 MB justo antes de '\n' tras palabra
        const size_t target_chunk = 1'000'000;
        vector<size_t> splits = {0};
        size_t pos = target_chunk;
        while (pos < text.size()) {
            while (pos < text.size() &&
                   !(text[pos] == '\n' && text[pos - 1] != '\n' && text[pos - 1] != ' ')) {
                pos++;
            }
            if (pos < text.size()) {
                splits.push_back(pos);
                pos += target_chunk;
            }
        }
        splits.push_back(text.size());

        int n_chunks = (int)splits.size() - 1;
        vector<vector<int>> chunk_ids(n_chunks);

        #pragma omp parallel
        {
            unordered_map<string, vector<int>> local_cache;
            local_cache.reserve(8192);

            #pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < n_chunks; c++) {
                chunk_ids[c] = encode_range(text, splits[c], splits[c + 1], local_cache);
            }
        }

        size_t total_tokens = 0;
        for (const auto& v : chunk_ids) total_tokens += v.size();

        vector<int> all_ids;
        all_ids.reserve(total_tokens);
        for (auto& v : chunk_ids) {
            all_ids.insert(all_ids.end(), v.begin(), v.end());
        }
        return all_ids;
    }

    string decode(const vector<int>& ids) const {
        string out;
        for (int id : ids) {
            if (id >= 0 && id < (int)vocabulary.size()) {
                out += vocabulary[id];
            }
        }
        return out;
    }
};