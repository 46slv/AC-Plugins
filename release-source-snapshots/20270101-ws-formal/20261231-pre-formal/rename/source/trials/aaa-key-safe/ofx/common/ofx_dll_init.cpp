// Per-DLL entry point for every AC Suite .ofx plugin.
//
// MSVC OpenMP workers must never spin after the plugin DLL is unloaded:
// hosts (Resolve, ofx_host_runner, suite_bench) FreeLibrary the plugin, and
// spinning vcomp workers left behind crash the host. Setting the passive
// wait policy at DLL_PROCESS_ATTACH (vcomp140.dll is delay-loaded, see
// CMakeLists.txt, so it cannot read its environment before this runs) makes
// OpenMP workers sleep instead of spinning.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

BOOL WINAPI DllMain(HINSTANCE /*hinst*/, DWORD reason, LPVOID /*reserved*/) {
    if (reason == DLL_PROCESS_ATTACH) {
        SetEnvironmentVariableA("OMP_WAIT_POLICY", "PASSIVE");
    }
    return TRUE;
}
