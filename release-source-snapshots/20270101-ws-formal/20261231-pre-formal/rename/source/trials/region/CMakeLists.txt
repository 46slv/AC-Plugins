cmake_minimum_required(VERSION 3.20)
project(ACColorKeySmootherOFX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(RESOLVE_OFX_SDK "C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX" CACHE PATH "Resolve bundled OpenFX SDK")
set(OFX_INCLUDE "${RESOLVE_OFX_SDK}/OpenFX-1.4/include")
set(SUPPORT_INCLUDE "${RESOLVE_OFX_SDK}/Support/include")
set(SUPPORT_LIB "${RESOLVE_OFX_SDK}/Support/Library")

if(NOT EXISTS "${OFX_INCLUDE}/ofxCore.h")
    message(FATAL_ERROR "OpenFX SDK not found at ${RESOLVE_OFX_SDK}")
endif()

add_library(ofx_support_obj OBJECT
    "${SUPPORT_LIB}/ofxsCore.cpp"
    "${SUPPORT_LIB}/ofxsImageEffect.cpp"
    "${SUPPORT_LIB}/ofxsInteract.cpp"
    "${SUPPORT_LIB}/ofxsLog.cpp"
    "${SUPPORT_LIB}/ofxsMultiThread.cpp"
    "${SUPPORT_LIB}/ofxsParams.cpp"
    "${SUPPORT_LIB}/ofxsProperty.cpp"
    "${SUPPORT_LIB}/ofxsPropertyValidation.cpp"
)
target_include_directories(ofx_support_obj PRIVATE "${OFX_INCLUDE}" "${SUPPORT_INCLUDE}")
target_compile_definitions(ofx_support_obj PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)

add_library(ac_core STATIC
    src/ac_colorkey_core.cpp
    src/ac_smoother_core.cpp
    src/ac_cuda.cpp
)
target_include_directories(ac_core PUBLIC src)
target_compile_definitions(ac_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(ac_core PRIVATE /fp:precise /arch:AVX2 /openmp /W3 /utf-8)
endif()

function(add_ac_ofx TARGET_NAME SOURCE_FILE)
    add_library(${TARGET_NAME} MODULE ${SOURCE_FILE} $<TARGET_OBJECTS:ofx_support_obj>)
    target_include_directories(${TARGET_NAME} PRIVATE "${OFX_INCLUDE}" "${SUPPORT_INCLUDE}" src)
    target_compile_definitions(${TARGET_NAME} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(MSVC)
        target_compile_options(${TARGET_NAME} PRIVATE /fp:precise /arch:AVX2 /openmp /W3 /utf-8)
        target_link_options(${TARGET_NAME} PRIVATE /DELAYLOAD:vcomp140.dll)
        target_link_libraries(${TARGET_NAME} PRIVATE delayimp.lib)
    endif()
    target_link_libraries(${TARGET_NAME} PRIVATE ac_core)
    set_target_properties(${TARGET_NAME} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${TARGET_NAME}"
        SUFFIX ".ofx"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${TARGET_NAME}.ofx.bundle/Contents/Win64"
    )
endfunction()

add_ac_ofx(ACColorKeyRegionTrial src/ac_colorkey_ofx.cpp)
add_ac_ofx(ACSmoother src/ac_smoother_ofx.cpp)

add_executable(ac_contract_tests tests/contract_tests.cpp)
target_link_libraries(ac_contract_tests PRIVATE ac_core)
if(MSVC)
    target_compile_options(ac_contract_tests PRIVATE /fp:precise /arch:AVX2 /openmp /W3 /utf-8)
endif()
set_target_properties(ac_contract_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_ofx_host_test tests/ofx_host_test.cpp)
target_include_directories(ac_ofx_host_test PRIVATE "${OFX_INCLUDE}" "${SUPPORT_INCLUDE}" src)
target_link_libraries(ac_ofx_host_test PRIVATE ac_core)
target_compile_definitions(ac_ofx_host_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(ac_ofx_host_test PRIVATE /W3 /utf-8)
endif()
set_target_properties(ac_ofx_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_bench tests/ac_bench.cpp)
target_link_libraries(ac_bench PRIVATE ac_core)
target_compile_definitions(ac_bench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(ac_bench PRIVATE /fp:precise /arch:AVX2 /openmp /W3 /utf-8)
endif()
set_target_properties(ac_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_region_tests tests/region_tests.cpp)
target_link_libraries(ac_region_tests PRIVATE ac_core)
if(MSVC)
    target_compile_options(ac_region_tests PRIVATE /fp:precise /arch:AVX2 /openmp /W3 /utf-8)
endif()
set_target_properties(ac_region_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_region_ofx_host_test tests/region_ofx_host_test.cpp)
target_include_directories(ac_region_ofx_host_test PRIVATE "${OFX_INCLUDE}" "${SUPPORT_INCLUDE}" src)
target_link_libraries(ac_region_ofx_host_test PRIVATE ac_core)
target_compile_definitions(ac_region_ofx_host_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(ac_region_ofx_host_test PRIVATE /W3 /utf-8)
endif()
set_target_properties(ac_region_ofx_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_stage_tests tests/stage_tests.cpp)
target_include_directories(ac_stage_tests PRIVATE src)
set_target_properties(ac_stage_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ac_region_stage_matrix tests/region_stage_matrix.cpp)
target_include_directories(ac_region_stage_matrix PRIVATE "${OFX_INCLUDE}" "${SUPPORT_INCLUDE}" src)
target_link_libraries(ac_region_stage_matrix PRIVATE ac_core)
target_compile_definitions(ac_region_stage_matrix PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
    target_compile_options(ac_region_stage_matrix PRIVATE /W3 /utf-8)
endif()
set_target_properties(ac_region_stage_matrix PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")
