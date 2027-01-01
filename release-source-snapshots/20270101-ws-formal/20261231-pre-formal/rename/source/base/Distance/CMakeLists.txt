cmake_minimum_required(VERSION 3.20)
project(ACDistanceGradationOFX LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(RESOLVE_OFX_SDK "C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX" CACHE PATH "Resolve bundled OpenFX SDK")
set(SUPPORT "${RESOLVE_OFX_SDK}/Support")
set(LIBRARY
 "${SUPPORT}/Library/ofxsCore.cpp" "${SUPPORT}/Library/ofxsImageEffect.cpp"
 "${SUPPORT}/Library/ofxsInteract.cpp" "${SUPPORT}/Library/ofxsLog.cpp"
 "${SUPPORT}/Library/ofxsMultiThread.cpp" "${SUPPORT}/Library/ofxsParams.cpp"
 "${SUPPORT}/Library/ofxsProperty.cpp" "${SUPPORT}/Library/ofxsPropertyValidation.cpp")

add_library(ACDistanceGradation MODULE src/distance_gradation_ofx.cpp src/distance_gradation_core.cpp src/distance_gradation_cuda.cpp ${LIBRARY})
target_include_directories(ACDistanceGradation PRIVATE "${RESOLVE_OFX_SDK}/OpenFX-1.4/include" "${SUPPORT}/include" src)
target_compile_definitions(ACDistanceGradation PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(ACDistanceGradation PRIVATE /fp:precise /arch:AVX2 /openmp /W3)
# Delay-load the OpenMP runtime: our DllMain sets OMP_WAIT_POLICY=PASSIVE at
# PROCESS_ATTACH, and vcomp140.dll must not read its environment before that.
# (Eagerly loaded vcomp workers left spinning crash hosts that FreeLibrary
# the plugin; passive workers unload cleanly.)
target_link_options(ACDistanceGradation PRIVATE /DELAYLOAD:vcomp140.dll)
target_link_libraries(ACDistanceGradation PRIVATE delayimp.lib)
set_target_properties(ACDistanceGradation PROPERTIES PREFIX "" OUTPUT_NAME "ACDistanceGradation" SUFFIX ".ofx"
 RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/ACDistanceGradation.ofx.bundle/Contents/Win64"
 LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/ACDistanceGradation.ofx.bundle/Contents/Win64"
 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/ACDistanceGradation.ofx.bundle/Contents/Win64"
 LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/ACDistanceGradation.ofx.bundle/Contents/Win64")

add_executable(contract_tests src/distance_gradation_core.cpp tests/contract_tests.cpp)
target_compile_options(contract_tests PRIVATE /fp:precise /arch:AVX2 /openmp /W3)
target_include_directories(contract_tests PRIVATE src)
set_target_properties(contract_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")

add_executable(ofx_host_test tests/ofx_host_test.cpp)
target_include_directories(ofx_host_test PRIVATE "${RESOLVE_OFX_SDK}/OpenFX-1.4/include" "${SUPPORT}/include" src)
set_target_properties(ofx_host_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release")
