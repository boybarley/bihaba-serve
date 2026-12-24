#pragma once
#include <algorithm>

// Kebijakan: kapan memakai draft model dan seberapa lebar. Murni CPU, disimulasikan tanpa GPU di tests/test_dbagah.py.
struct DbPolicy {
    double acc[10] = {0}, tot[10] = {0};     // penerimaan nyata per rentang keyakinan
    double T = 0.0, Q = 0.0;                 // token dan ms ronde draft (rata-rata berpeluruh)
    double td = 13.0;                        // ms menyusun draf
    int skip = 0, backoff = 0;
    long rounds = 0, idle = 0;

    void begin(const double cost[9]) { T = 3.0; Q = cost[8] + td; skip = 0; backoff = 0; }
    bool due() const { return skip <= 0; }
    void token(int n) { if (skip > 0) skip -= n; }
    double rate() const { return Q > 0.0 ? T / Q : 0.0; }
    double prob(float c) const {
        const int b = std::min(9, std::max(0, int(c * 10.0f)));
        return std::min(0.995, (acc[b] + 4.0 * 0.9 * double(c)) / (tot[b] + 4.0));
    }
    int choose(const float* conf, int n, const double cost[9]) const {
        double cum = 1.0, e = 1.0, best = 1.0 / cost[1];
        int k = 0;
        for (int i = 1; i <= n; ++i) {
            cum *= prob(conf[i - 1]);
            e += cum;
            if (e / cost[i + 1] > best) { best = e / cost[i + 1]; k = i; }
        }
        return k;
    }
    void observe(const float* conf, int k, int accepted) {      // posisi sesudah penolakan pertama tidak memberi informasi
        for (int i = 0; i < std::min(k, accepted + 1); ++i) {
            const int b = std::min(9, std::max(0, int(conf[i] * 10.0f)));
            tot[b] += 1.0;
            if (i < accepted) acc[b] += 1.0;
            if (tot[b] > 200.0) { tot[b] *= 0.5; acc[b] *= 0.5; }
        }
    }
    void after(int tokens, double ms, const double cost[9]) {
        ++rounds;
        T = 0.85 * T + tokens;
        Q = 0.85 * Q + ms;
        if (rate() * cost[1] < 1.02) { backoff = std::min(48, std::max(4, backoff * 2)); skip = backoff; ++idle; }
        else backoff = 0;
    }
};
