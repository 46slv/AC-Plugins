cmake_minimum_required(VERSION 3.20)
project(ACSuite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ANIMECOMP_OFX_SDK "C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX" CACHE PATH "Resolve OpenFX SDK root")
set(OFX_INCLUDE_DIR "${ANIMECOMP_OFX_SDK}/OpenFX-1.4/include")
set(OFX_SUPPORT_INCLUDE_DIR "${ANIMECOMP_OFX_SDK}/Support/include")
set(OFX_SUPPORT_DIR "${ANIMECOMP_OFX_SDK}/Support/Library")

if(NOT EXISTS "${OFX_INCLUDE_DIR}/ofxCore.h")
    message(FATAL_ERROR "OpenFX SDK not found at ${ANIMECOMP_OFX_SDK}")
endif()

add_library(animecomp_core STATIC
    core/src/filters.cpp
    core/src/light_wrap.cpp
    core/src/rim_fill.cpp
    core/src/inner_flare.cpp
    core/src/line_tools.cpp
    core/src/grad_flare.cpp
    core/src/blur_morph.cpp
    core/src/outline_emboss.cpp
    core/src/p2_olm.cpp
    core/src/p2_utils.cpp
    core/src/p3_finish_motion.cpp
    core/src/p3_vfx_filters.cpp
)
target_include_directories(animecomp_core PUBLIC core/include)

# Dedicated CelRestore core target (donor compiler semantics; linked only by AC AntiAntiAlias).
add_library(celrestore_core STATIC core/src/celrestore_core.cpp)
target_include_directories(celrestore_core PUBLIC core/include)
target_compile_definitions(animecomp_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(animecomp_core PRIVATE /utf-8 /fp:precise /arch:AVX2 /openmp)
endif()

# Compile the 8 OpenFX Support sources ONCE as an OBJECT library (preserves DLL exports in every .ofx).
add_library(ofx_support_obj OBJECT
    "${OFX_SUPPORT_DIR}/ofxsCore.cpp"
    "${OFX_SUPPORT_DIR}/ofxsImageEffect.cpp"
    "${OFX_SUPPORT_DIR}/ofxsInteract.cpp"
    "${OFX_SUPPORT_DIR}/ofxsLog.cpp"
    "${OFX_SUPPORT_DIR}/ofxsMultiThread.cpp"
    "${OFX_SUPPORT_DIR}/ofxsParams.cpp"
    "${OFX_SUPPORT_DIR}/ofxsProperty.cpp"
    "${OFX_SUPPORT_DIR}/ofxsPropertyValidation.cpp"
)
target_include_directories(ofx_support_obj PRIVATE "${OFX_INCLUDE_DIR}" "${OFX_SUPPORT_INCLUDE_DIR}")
target_compile_definitions(ofx_support_obj PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)

function(add_animecomp_ofx TARGET_NAME SOURCE_FILE)
    # ofx_dll_init.cpp provides DllMain for each .ofx DLL (OMP_WAIT_POLICY);
    # ofx_cuda_runtime.cpp is the shared dynamic CUDA/NVRTC runtime.
    add_library(${TARGET_NAME} MODULE ${SOURCE_FILE} ofx/common/ofx_dll_init.cpp ofx/common/ofx_cuda_runtime.cpp ofx/common/ofx_cuda_filters.cpp $<TARGET_OBJECTS:ofx_support_obj>)
    target_include_directories(${TARGET_NAME} PRIVATE
        "${OFX_INCLUDE_DIR}"
        "${OFX_SUPPORT_INCLUDE_DIR}"
        core/include
        ofx/common
    )
    target_compile_definitions(${TARGET_NAME} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(MSVC)
        target_compile_options(${TARGET_NAME} PRIVATE /utf-8 /fp:precise /arch:AVX2 /openmp)
        # Delay-load OpenMP: DllMain sets OMP_WAIT_POLICY=PASSIVE at
        # PROCESS_ATTACH, before vcomp140.dll may read its environment.
        target_link_options(${TARGET_NAME} PRIVATE /DELAYLOAD:vcomp140.dll)
    endif()
    target_link_libraries(${TARGET_NAME} PRIVATE animecomp_core delayimp.lib)
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
        OUTPUT_NAME "${TARGET_NAME}"
        PREFIX ""
        SUFFIX ".ofx"
    )
endfunction()

# Phase 0 & P0
add_animecomp_ofx(ACPassthrough    ofx/template_passthrough/passthrough_ofx.cpp)
add_animecomp_ofx(ACLightWrap      ofx/light_wrap/light_wrap_ofx.cpp)
add_animecomp_ofx(ACRimFill        ofx/rim_fill/rim_fill_ofx.cpp)
add_animecomp_ofx(ACInnerFlare     ofx/inner_flare/inner_flare_ofx.cpp)
add_animecomp_ofx(ACInnerFlareRot  ofx/inner_flare/inner_flare_rot_ofx.cpp)

# P1
add_animecomp_ofx(ACInkingLineBlur ofx/line_tools/inking_line_blur_ofx.cpp)
add_animecomp_ofx(ACCellLineEraser ofx/line_tools/cell_line_eraser_ofx.cpp)
add_animecomp_ofx(ACTargetGrad     ofx/grad_flare/target_grad_ofx.cpp)
add_animecomp_ofx(ACFsFlare        ofx/grad_flare/fs_flare_ofx.cpp)
add_animecomp_ofx(ACCelBlur        ofx/blur_morph/cel_blur_ofx.cpp)
add_animecomp_ofx(ACMaxBlur        ofx/blur_morph/max_blur_ofx.cpp)
add_animecomp_ofx(ACOutline        ofx/outline_emboss/outline_ofx.cpp)
add_animecomp_ofx(ACCellEmboss     ofx/outline_emboss/cell_emboss_ofx.cpp)

# P2
add_animecomp_ofx(ACAnimeSmoother  ofx/p2_olm/anime_smoother_ofx.cpp)
add_animecomp_ofx(ACAntiAntiAlias  ofx/p2_olm/anti_anti_alias_ofx.cpp)
target_link_libraries(ACAntiAntiAlias PRIVATE celrestore_core)
target_sources(ACAntiAntiAlias PRIVATE ofx/p2_olm/aaa_cuda.cpp)
add_animecomp_ofx(ACUVMap          ofx/p2_olm/uv_map_ofx.cpp)
add_animecomp_ofx(ACColorTools     ofx/p2_utils/color_tools_ofx.cpp)
add_animecomp_ofx(ACLineAlphaTools ofx/p2_utils/line_alpha_tools_ofx.cpp)

# P3 FinishFX / ActionLines / AnimeMotion
add_animecomp_ofx(ACFinishFX    ofx/p3_finish_motion/finish_fx_ofx.cpp)
add_animecomp_ofx(ACActionLines ofx/p3_finish_motion/action_lines_ofx.cpp)
add_animecomp_ofx(ACAnimeMotion ofx/p3_finish_motion/anime_motion_ofx.cpp)

# P3-18 VFX / P3-19 Utility Filters
add_animecomp_ofx(ACVFX     ofx/p3_vfx_filters/vfx_ofx.cpp)
add_animecomp_ofx(ACFilters ofx/p3_vfx_filters/filters_ofx.cpp)

# Tests & Harness
add_executable(phase0_core_tests tests/phase0_core_tests.cpp)
if(MSVC)
    target_compile_options(phase0_core_tests PRIVATE /fp:precise /arch:AVX2 /openmp)
endif()
target_link_libraries(phase0_core_tests PRIVATE animecomp_core)
set_target_properties(phase0_core_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release"
)

add_executable(ofx_host_runner tests/harness/ofx_host_runner.cpp)
target_include_directories(ofx_host_runner PRIVATE "${OFX_INCLUDE_DIR}" "${OFX_SUPPORT_INCLUDE_DIR}")
target_compile_definitions(ofx_host_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
set_target_properties(ofx_host_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release"
)

# Separate Windows private GPU probe; no suite/common modifications or installation.
if(WIN32)
add_executable(aaa_cuda_probe tests/aaa_cuda_probe.cpp ofx/p2_olm/aaa_cuda.cpp ofx/common/ofx_cuda_runtime.cpp)
target_include_directories(aaa_cuda_probe PRIVATE core/include ofx/p2_olm ofx/common)
target_compile_definitions(aaa_cuda_probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(aaa_cuda_probe PRIVATE celrestore_core)
if(MSVC)
    target_compile_options(aaa_cuda_probe PRIVATE /utf-8 /fp:precise /arch:AVX2)
endif()
set_target_properties(aaa_cuda_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")
endif()
