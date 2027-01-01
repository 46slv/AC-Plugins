// Benchmark harness for AC ColorKey & AC Smoother (CPU and CUDA) at 1080p and 4K.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "ac_colorkey_core.h"
#include "ac_smoother_core.h"
#include "ac_cuda.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

void make_cel_frame(std::vector<float>& img, int W, int H) {
    img.assign(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 0.0f);
    const float SKIN[3] = {0.95f, 0.80f, 0.70f};
    const float SHAD1[3] = {0.78f, 0.58f, 0.48f};
    const float SHAD2[3] = {0.58f, 0.38f, 0.34f};
    const float HAIR[3] = {0.15f, 0.28f, 0.78f};
    const float LINE[3] = {0.02f, 0.02f, 0.02f};

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 4u;
            int dx = x - W / 2;
            int dy = y - H / 2;
            float r2 = float(dx * dx + dy * dy);
            float R = float(H) * 0.40f;
            if (r2 > R * R) {
                img[o] = img[o+1] = img[o+2] = img[o+3] = 0.0f;
                continue;
            }
            // Curved ink outline + diagonal internal line
            float dist_edge = std::fabs(std::sqrt(r2) - R);
            int diag = std::abs(dx - dy / 3);
            if (dist_edge < 2.0f || diag <= 1) {
                img[o] = LINE[0]; img[o+1] = LINE[1]; img[o+2] = LINE[2]; img[o+3] = 1.0f;
            } else if (dx > dy / 3) {
                img[o] = HAIR[0]; img[o+1] = HAIR[1]; img[o+2] = HAIR[2]; img[o+3] = 1.0f;
            } else {
                // 3-color skin zone with curved/diagonal seams
                const float* c = SKIN;
                if (dy > dx / 4 + H / 12) c = SHAD2;
                else if (dy > dx / 3 - H / 16) c = SHAD1;
                img[o] = c[0]; img[o+1] = c[1]; img[o+2] = c[2]; img[o+3] = 1.0f;
            }
        }
    }
}

void bench_res(const char* tag, int W, int H, int iters) {
    std::printf("\n=== Resolution: %s (%dx%d, %d iters) ===\n", tag, W, H, iters);
    std::vector<float> src, matte(static_cast<size_t>(W) * H * 4u), dst(static_cast<size_t>(W) * H * 4u);
    make_cel_frame(src, W, H);

    ac::ColorKeyParams kp_line;
    kp_line.enabled[0] = true;
    kp_line.colors[0][0] = 0.02f; kp_line.colors[0][1] = 0.02f; kp_line.colors[0][2] = 0.02f;
    kp_line.tolerance = 0.03f;
    kp_line.output_mode = ac::KEY_OUT_MATTE;

    ac::ColorKeyParams kp_3seam;
    kp_3seam.enabled[0] = true; kp_3seam.colors[0][0] = 0.95f; kp_3seam.colors[0][1] = 0.80f; kp_3seam.colors[0][2] = 0.70f;
    kp_3seam.enabled[1] = true; kp_3seam.colors[1][0] = 0.78f; kp_3seam.colors[1][1] = 0.58f; kp_3seam.colors[1][2] = 0.48f;
    kp_3seam.enabled[2] = true; kp_3seam.colors[2][0] = 0.58f; kp_3seam.colors[2][1] = 0.38f; kp_3seam.colors[2][2] = 0.34f;
    kp_3seam.match_mode = ac::MATCH_OKLAB;
    kp_3seam.selection_mode = ac::SELECT_SEAM;
    kp_3seam.expand = 1;
    kp_3seam.output_mode = ac::KEY_OUT_MATTE;

    ac::SmootherParams sp_aa;
    sp_aa.mode = ac::SMOOTH_STAIRCASE_AA;
    sp_aa.invert_mask = true;

    ac::SmootherParams sp_soft;
    sp_soft.mode = ac::SMOOTH_BOUNDARY_SOFTEN;
    sp_soft.soften_radius = 4.0f;
    sp_soft.invert_mask = true;

    // Warmup
    ac::render_colorkey(src.data(), matte.data(), W, H, ac::MaskView{}, kp_line);
    ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{matte.data(), 4}, sp_aa);

    auto measure_cpu = [&](const char* name, auto fn) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("  CPU  %-34s: %7.2f ms/f (%6.1f fps)\n", name, ms, 1000.0 / ms);
    };

    measure_cpu("ColorKey (line matte)", [&]() {
        ac::render_colorkey(src.data(), matte.data(), W, H, ac::MaskView{}, kp_line);
    });
    measure_cpu("ColorKey (3-color OKLab Seam+exp1)", [&]() {
        ac::render_colorkey(src.data(), dst.data(), W, H, ac::MaskView{}, kp_3seam);
    });
    measure_cpu("Smoother (Staircase AA + Mask)", [&]() {
        ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{matte.data(), 4}, sp_aa);
    });
    measure_cpu("Smoother (Boundary Soften r=4)", [&]() {
        ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{matte.data(), 4}, sp_soft);
    });
    measure_cpu("Chained (ColorKey -> Staircase AA)", [&]() {
        ac::render_colorkey(src.data(), matte.data(), W, H, ac::MaskView{}, kp_line);
        ac::render_smoother(src.data(), dst.data(), W, H, ac::MaskView{matte.data(), 4}, sp_aa);
    });

    if (!ac::cuda_is_available()) return;

    typedef int CUresult; typedef int CUdevice; typedef void* CUcontext; typedef void* CUstream; typedef unsigned long long CUdeviceptr;
    HMODULE hcu = LoadLibraryA("nvcuda.dll");
    if (!hcu) return;
    auto cuInit = (CUresult(__stdcall*)(unsigned int))GetProcAddress(hcu, "cuInit");
    auto cuDeviceGet = (CUresult(__stdcall*)(CUdevice*, int))GetProcAddress(hcu, "cuDeviceGet");
    auto cuCtxCreate = (CUresult(__stdcall*)(CUcontext*, unsigned int, CUdevice))GetProcAddress(hcu, "cuCtxCreate_v2");
    auto cuCtxDestroy = (CUresult(__stdcall*)(CUcontext))GetProcAddress(hcu, "cuCtxDestroy_v2");
    auto cuStreamCreate = (CUresult(__stdcall*)(CUstream*, unsigned int))GetProcAddress(hcu, "cuStreamCreate");
    auto cuStreamDestroy = (CUresult(__stdcall*)(CUstream))GetProcAddress(hcu, "cuStreamDestroy_v2");
    auto cuStreamSync = (CUresult(__stdcall*)(CUstream))GetProcAddress(hcu, "cuStreamSynchronize");
    auto cuMemAlloc = (CUresult(__stdcall*)(CUdeviceptr*, size_t))GetProcAddress(hcu, "cuMemAlloc_v2");
    auto cuMemFree = (CUresult(__stdcall*)(CUdeviceptr))GetProcAddress(hcu, "cuMemFree_v2");
    auto cuHtoD = (CUresult(__stdcall*)(CUdeviceptr, const void*, size_t))GetProcAddress(hcu, "cuMemcpyHtoD_v2");

    CUdevice dev = 0; CUcontext ctx = nullptr; CUstream stream = nullptr;
    if (cuInit(0) != 0 || cuDeviceGet(&dev, 0) != 0 || cuCtxCreate(&ctx, 0, dev) != 0 || cuStreamCreate(&stream, 0) != 0) return;

    size_t bytes = static_cast<size_t>(W) * H * 16;
    CUdeviceptr d_src = 0, d_matte = 0, d_dst = 0;
    cuMemAlloc(&d_src, bytes); cuMemAlloc(&d_matte, bytes); cuMemAlloc(&d_dst, bytes);
    cuHtoD(d_src, src.data(), bytes);
    ac::CudaMaskDesc cm_none;
    ac::CudaMaskDesc cm_matte{(const void*)d_matte, W * 16, 0, 0, W, H, 4, false};

    // Warmup GPU (includes NVRTC compile on first call)
    ac::render_colorkey_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_matte, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_none, kp_line);
    ac::render_smoother_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_matte, sp_aa);
    cuStreamSync(stream);

    auto measure_gpu = [&](const char* name, auto fn) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        cuStreamSync(stream);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("  CUDA %-34s: %7.2f ms/f (%6.1f fps)\n", name, ms, 1000.0 / ms);
    };

    measure_gpu("ColorKey (line matte)", [&]() {
        ac::render_colorkey_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_matte, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_none, kp_line);
    });
    measure_gpu("ColorKey (3-color OKLab Seam+exp1)", [&]() {
        ac::render_colorkey_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_none, kp_3seam);
    });
    measure_gpu("Smoother (Staircase AA + Mask)", [&]() {
        ac::render_smoother_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_matte, sp_aa);
    });
    measure_gpu("Smoother (Boundary Soften r=4)", [&]() {
        ac::render_smoother_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_matte, sp_soft);
    });
    measure_gpu("Chained (ColorKey -> Staircase AA)", [&]() {
        ac::render_colorkey_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_matte, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_none, kp_line);
        ac::render_smoother_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H, (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm_matte, sp_aa);
    });

    cuMemFree(d_src); cuMemFree(d_matte); cuMemFree(d_dst);
    cuStreamDestroy(stream); cuCtxDestroy(ctx);
}

} // namespace

int main() {
    bench_res("1080p", 1920, 1080, 10);
    bench_res("4K UHD", 3840, 2160, 10);
    return 0;
}
