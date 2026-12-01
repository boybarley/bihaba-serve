// cek_shader — kompilasi file .metal persis seperti engine (newLibraryWithSource + MTLMathModeFast), tanpa model.
// Dipakai CI (.github/workflows/ci.yml) dan bisa dijalankan lokal:
//   clang -O2 -fobjc-arc -framework Metal -framework Foundation scripts/cek_shader.m -o build/cek_shader
//   build/cek_shader engines/qwen35/kernels.metal engines/qwen35/vision.metal engines/transformer/kernels.metal
// Kode keluar: 0 = semua terkompilasi, 1 = ada galat kompilasi, 2 = tidak ada perangkat Metal (CI: lewati + peringatan).
// Catatan: spesialisasi function constant (EPI, GPF, …) baru dikompilasi saat PSO dibuat — itu tetap teruji di Mac.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "cek_shader: tidak ada perangkat Metal\n"); return 2; }
        printf("perangkat: %s\n", [[dev name] UTF8String]);
        int gagal = 0;
        for (int i = 1; i < argc; ++i) {
            NSError* e = nil;
            NSString* src = [NSString stringWithContentsOfFile:@(argv[i]) encoding:NSUTF8StringEncoding error:&e];
            if (!src) { printf("✗ %s: tidak bisa dibaca\n", argv[i]); ++gagal; continue; }
            MTLCompileOptions* opts = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeFast; }
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
            if (!lib) {
                printf("✗ %s:\n%s\n", argv[i], [[e localizedDescription] UTF8String]);
                ++gagal;
            } else {
                printf("✓ %s: %lu fungsi\n", argv[i], (unsigned long)[[lib functionNames] count]);
            }
        }
        return gagal ? 1 : 0;
    }
}
