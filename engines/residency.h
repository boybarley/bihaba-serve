// bihaba — Residency set + heartbeat: bobot tetap ter-wire GPU selama server dipakai (1.8.6.dev1).
//
// Masalah (diukur M1 Max, Bihaba MoE): bobot = file mmap yang dibungkus newBufferWithBytesNoCopy. Metal hanya me-wire
// buffer seperti itu selama ada command yang memakainya dan melepasnya ±2 s kemudian. Request berikutnya setelah diam
// ≥10 s menunggu seluruh bobot di-wire ulang: prefill 22 token 83 → 478 ms (tanpa page-in dari disk: halamannya masih
// di RAM, hanya tidak ter-wire untuk GPU).
//
// Obat (pola yang sama dengan llama.cpp ggml-metal, #17766): satu MTLResidencySet berisi bobot + KV/state, dan heartbeat
// (timer GCD tiap 500 ms) yang memanggil requestResidency selama BIHABA_RESIDENCY_KEEP_S detik (default 600) setelah
// request terakhir. Lewat itu, atau bila macOS kekurangan memori (kern.memorystatus_vm_pressure_level > 1), set
// dilepas (endResidency) sehingga server yang diam mengembalikan memorinya seperti sebelumnya.
// Set TIDAK dipasang ke command queue: command buffer dari queue yang memegang set menunggu SELURUH set ter-wire,
// sehingga request pertama setelah set lepas justru lebih lambat. Hanya angka waktu yang berubah, bukan hasil hitung.
// BIHABA_RESIDENCY_KEEP_S=0 → mati. Butuh macOS 15+; di sistem lama tidak melakukan apa-apa.
#pragma once
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#define BIHABA_HAS_RSET 1
#else
#define BIHABA_HAS_RSET 0
#endif

struct BihabaResidency {
    id set = nil;                       // id<MTLResidencySet>
    dispatch_source_t timer = nil;
    std::atomic<double> last{0.0};
    std::atomic<bool> held{false};
    double keep_s = 600.0;
    size_t bytes = 0;
    int n = 0;

    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static int pressure() {             // 1 normal, 2 warn, 4 critical (0 = tidak terbaca → anggap normal)
        int lvl = 0; size_t sz = sizeof(lvl);
        if (sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &sz, nullptr, 0) != 0) return 0;
        return lvl;
    }

    // Dipanggil saat request masuk dan selesai: hitung mundur keep_s dimulai lagi.
    void touch() { last.store(now(), std::memory_order_relaxed); }

    bool start(id<MTLDevice> dev, const std::vector<id<MTLBuffer>>& bufs) {
        if (const char* e = getenv("BIHABA_RESIDENCY_KEEP_S")) keep_s = atof(e);
        if (!(keep_s > 0.0)) return false;
#if BIHABA_HAS_RSET
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
            d.label = @"bihaba";
            d.initialCapacity = bufs.size();
            NSError* err = nil;
            id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:d error:&err];
            if (!s) {
                fprintf(stderr, "WARNING: residency set gagal dibuat: %s\n", err ? err.localizedDescription.UTF8String : "?");
                return false;
            }
            for (id<MTLBuffer> b : bufs) {
                if (!b) continue;
                [s addAllocation:b];
                bytes += b.length;
                ++n;
            }
            [s commit];
            set = s;
            touch();
            BihabaResidency* me = this;
            timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 0), 500 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
            dispatch_source_set_event_handler(timer, ^{ me->beat(); });
            dispatch_resume(timer);
            return true;
        }
#endif
        (void)dev; (void)bufs;
        return false;
    }

    void beat() {
#if BIHABA_HAS_RSET
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> s = set;
            if (!s) return;
            const bool want = (now() - last.load(std::memory_order_relaxed)) < keep_s && pressure() <= 1;
            if (want) {
                [s requestResidency];   // satu permintaan hanya bertahan ±2 s → diulang tiap 500 ms
                held.store(true, std::memory_order_relaxed);
            } else if (held.exchange(false)) {
                [s endResidency];       // diam lama / memori tertekan: kembalikan memori seperti sebelum residency
            }
        }
#endif
    }
};
