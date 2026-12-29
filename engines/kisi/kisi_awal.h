// KISI cold start: read a .kisi4 file into the buffer cache in parallel, before the engine's first use of the weights.
//
// From a cold page cache an engine that maps the file without copying faults the weights in from the SSD page by page
// during its warm-up (measured on Qwen3.5-35B-A3B, M1 Max: 9.5 of 10.7 s to the first token). kisi_awal_start() reads
// the file with n threads in 4 MiB pread chunks: first the tensors every token needs, then the experts and the token
// embedding (rows are read at random), then the vision tower. The pages land in the buffer cache the mapping shares,
// so the warm-up finds them in RAM. Nothing is copied into the engine and no byte of the file changes.
//
// A warm start pays nothing: 64 chunks spread over the file are checked with mincore first, and when all are in RAM
// the read does not start (the caller keeps its own prefetch after "ready"). A chunk already in RAM is skipped.
// Same method as engines/inkling (BIHABA_INK_AWAL), where it was measured: cold 8.1 -> 4.2 s, warm +0.9 %.
#pragma once
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "kisi_reader.h"

namespace kisi {

inline bool awal_resident(const uint8_t* p, uint64_t len, std::vector<char>& v) {
    const uintptr_t pg = uintptr_t(getpagesize()), a = uintptr_t(p) & ~(pg - 1);
    const size_t L = size_t(uintptr_t(p) + len - a), n = (L + pg - 1) / pg;
    v.resize(n);
#ifdef __APPLE__
    if (mincore((caddr_t)a, L, v.data()) != 0) return false;
#else
    if (mincore((void*)a, L, reinterpret_cast<unsigned char*>(v.data())) != 0) return false;
#endif
    for (size_t i = 0; i < n; ++i) if (!(v[i] & 1)) return false;
    return true;
}

// Group of a tensor: 0 used by every token, 1 experts and the token embedding, 2 vision tower.
inline int awal_group(const Tensor& t) {
    if (t.name.rfind("visual.", 0) == 0) return 2;
    if (t.ndim == 3 || t.name == "emb" || t.name.find(".switch_mlp.") != std::string::npos) return 1;
    return 0;
}

// Starts the read on `threads` threads (1 … 16) and returns true, or returns false when it did not start (threads 0,
// the file cannot be opened, or the file is already in RAM). Only the main file is read (shard 0).
inline bool awal_start(const File& f, const std::string& path, int threads) {
    threads = std::max(0, std::min(16, threads));
    if (!threads) return false;
    const uint8_t* const base = f.base();
    std::vector<std::pair<uint64_t, uint64_t>> grp[3];
    for (const Tensor& t : f.tensors_list()) {
        if (t.shard != 0 || !t.bytes || !t.data) continue;
        grp[awal_group(t)].push_back({uint64_t(t.data - base), t.bytes});
    }
    const uint64_t CH = 4ull << 20;
    struct Chunk { uint64_t off, len; int g; };
    auto chunks = std::make_shared<std::vector<Chunk>>();
    size_t n0 = 0;
    for (int g = 0; g < 3; ++g) {
        auto& r = grp[g];
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint64_t, uint64_t>> m;           // ranges, neighbours under 64 KiB apart merged
        for (auto& x : r) {
            if (!m.empty() && x.first <= m.back().first + m.back().second + (64u << 10))
                m.back().second = std::max(m.back().second, x.first + x.second - m.back().first);
            else m.push_back(x);
        }
        for (auto& x : m)
            for (uint64_t o = 0; o < x.second; o += CH) chunks->push_back({x.first + o, std::min(CH, x.second - o), g});
        if (g == 0) n0 = chunks->size();
    }
    if (chunks->empty()) return false;
    {
        std::vector<char> vec;
        const size_t ns = std::min<size_t>(64, chunks->size());
        size_t in = 0;
        for (size_t i = 0; i < ns; ++i) {
            const Chunk& c = (*chunks)[i * chunks->size() / ns];
            in += awal_resident(base + c.off, c.len, vec);
        }
        if (in == ns) { fprintf(stderr, "▸ baca awal: dilewati, berkas sudah di RAM\n"); return false; }
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct St { std::atomic<size_t> next{0}, done{0}, done0{0}, bytes{0}, bytes0{0}, skip{0}; };
    auto st = std::make_shared<St>();
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    for (int i = 0; i < threads; ++i)
        std::thread([=] {
            std::vector<uint8_t> buf(CH);
            std::vector<char> vec;
            for (size_t k; (k = st->next.fetch_add(1)) < chunks->size();) {
                const Chunk& c = (*chunks)[k];
                uint64_t got = 0;
                if (awal_resident(base + c.off, c.len, vec)) { st->skip += c.len; got = c.len; }
                while (got < c.len) {
                    const ssize_t r = ::pread(fd, buf.data(), size_t(c.len - got), off_t(c.off + got));
                    if (r <= 0) break;
                    got += uint64_t(r);
                }
                st->bytes += got;
                if (c.g == 0) {
                    st->bytes0 += got;
                    if (st->done0.fetch_add(1) + 1 == n0)
                        fprintf(stderr, "▸ baca awal: bobot tanpa expert %.2f GB dalam %.2f s\n", st->bytes0 / 1e9, secs());
                }
                if (st->done.fetch_add(1) + 1 == chunks->size()) {
                    fprintf(stderr, "▸ baca awal: %.1f GB (%.1f GB sudah di RAM) dengan %d thread dalam %.1f s\n",
                            st->bytes / 1e9, st->skip / 1e9, threads, secs());
                    ::close(fd);
                }
            }
        }).detach();
    return true;
}

}  // namespace kisi
