cmake_minimum_required(VERSION 3.20)
project(CelRestore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OFX_SDK "C:/ProgramData/Blackmagic Design/DaVinci Resolve/Support/Developer/OpenFX")
set(OFX_INCLUDE "${OFX_SDK}/OpenFX-1.4/include")
set(OFX_SUPPORT_INCLUDE "${OFX_SDK}/Support/include")
set(OFX_SUPPORT_LIB "${OFX_SDK}/Support/Library")

add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)

# core
add_library(celrestore_core STATIC core/src/celrestore_core.cpp)
target_include_directories(celrestore_core PUBLIC core/include)

# OFX plugin
set(OFX_SUPPORT_FILES
    ${OFX_SUPPORT_LIB}/ofxsCore.cpp
    ${OFX_SUPPORT_LIB}/ofxsImageEffect.cpp
    ${OFX_SUPPORT_LIB}/ofxsInteract.cpp
    ${OFX_SUPPORT_LIB}/ofxsLog.cpp
    ${OFX_SUPPORT_LIB}/ofxsMultiThread.cpp
    ${OFX_SUPPORT_LIB}/ofxsParams.cpp
    ${OFX_SUPPORT_LIB}/ofxsProperty.cpp
    ${OFX_SUPPORT_LIB}/ofxsPropertyValidation.cpp
)
add_library(CelRestore MODULE ofx/celrestore_ofx.cpp ${OFX_SUPPORT_FILES})
target_include_directories(CelRestore PRIVATE ${OFX_INCLUDE} ${OFX_SUPPORT_INCLUDE} core/include)
target_link_libraries(CelRestore PRIVATE celrestore_core)
set_target_properties(CelRestore PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/CelRestore.ofx.bundle/Contents/Win64"
)

# contract tests
add_executable(celrestore_contract_tests tests/contract_tests.cpp)
target_include_directories(celrestore_contract_tests PRIVATE core/include)
target_link_libraries(celrestore_contract_tests PRIVATE celrestore_core)
set_target_properties(celrestore_contract_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/Release")

# host runner
add_executable(ofx_host_runner tests/harness/ofx_host_runner.cpp)
target_include_directories(ofx_host_runner PRIVATE ${OFX_INCLUDE} ${OFX_SUPPORT_INCLUDE})
set_target_properties(ofx_host_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/Release"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/Release")
