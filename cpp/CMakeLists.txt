cmake_minimum_required(VERSION 3.16)
project(aethertts LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AETHERTTS_BUILD_CLI "Build standalone C++ CLI binary" ON)
option(AETHERTTS_BUILD_TESTS "Build C++ unit & integration tests" ON)
option(AETHERTTS_BUILD_SHARED "Build shared C API library (libaethertts_c_api)" ON)

# ------------------------------------------------------------------------------
# Locate ONNX Runtime (supports official tarball, NuGet unpack, or system install)
# Pass -DONNXRUNTIME_DIR=/path/to/onnxruntime or set ENV{ONNXRUNTIME_DIR}
# ------------------------------------------------------------------------------
set(ONNXRUNTIME_DIR "" CACHE PATH "Path to ONNX Runtime SDK directory")
if(NOT ONNXRUNTIME_DIR AND DEFINED ENV{ONNXRUNTIME_DIR})
  set(ONNXRUNTIME_DIR "$ENV{ONNXRUNTIME_DIR}")
endif()

set(_ORT_INCLUDE_HINTS
  "${ONNXRUNTIME_DIR}/include"
  "${ONNXRUNTIME_DIR}/build/native/include"
  "/usr/local/include/onnxruntime"
  "/usr/include/onnxruntime"
)

# Determine NuGet runtime identifier hint for convenience
if(WIN32)
  set(_ORT_RID "win-x64")
elseif(APPLE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(_ORT_RID "osx-arm64")
  else()
    set(_ORT_RID "osx-x64")
  endif()
elseif(ANDROID)
  set(_ORT_RID "android")
else()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_ORT_RID "linux-arm64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm")
    set(_ORT_RID "linux-arm")
  else()
    set(_ORT_RID "linux-x64")
  endif()
endif()

set(_ORT_LIB_HINTS
  "${ONNXRUNTIME_DIR}/lib"
  "${ONNXRUNTIME_DIR}/lib64"
  "${ONNXRUNTIME_DIR}/runtimes/${_ORT_RID}/native"
  "/usr/local/lib"
  "/usr/lib"
)

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${_ORT_INCLUDE_HINTS}
)

find_library(ONNXRUNTIME_LIB
  NAMES onnxruntime libonnxruntime
  HINTS ${_ORT_LIB_HINTS}
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR
    "Could not find ONNX Runtime headers/library.\n"
    "  ONNXRUNTIME_INCLUDE_DIR = ${ONNXRUNTIME_INCLUDE_DIR}\n"
    "  ONNXRUNTIME_LIB         = ${ONNXRUNTIME_LIB}\n"
    "Pass -DONNXRUNTIME_DIR=/path/to/onnxruntime-sdk (official release or unpacked NuGet)."
  )
endif()

get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime lib    : ${ONNXRUNTIME_LIB}")

# ------------------------------------------------------------------------------
# Core C++17 static library (zero deps beyond ONNX Runtime + C++17 STL)
# ------------------------------------------------------------------------------
add_library(aethertts_core STATIC
  src/meta.cpp
  src/lexicon_frontend.cpp
  src/streaming_engine.cpp
)

target_include_directories(aethertts_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(aethertts_core PUBLIC ${ONNXRUNTIME_LIB})

if(MSVC)
  target_compile_options(aethertts_core PRIVATE /W3 /utf-8)
else()
  target_compile_options(aethertts_core PRIVATE -Wall -Wextra -O3)
endif()

# ------------------------------------------------------------------------------
# Stable C ABI shared library (for Python, Go, Rust, C#, Java, Swift, Node, C)
# ------------------------------------------------------------------------------
if(AETHERTTS_BUILD_SHARED)
  add_library(aethertts_c_api SHARED src/c_api.cpp)
  target_compile_definitions(aethertts_c_api PRIVATE AETHERTTS_BUILD_SHARED_LIBS)
  target_link_libraries(aethertts_c_api PRIVATE aethertts_core)
  target_include_directories(aethertts_c_api PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  set_target_properties(aethertts_c_api PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "$ORIGIN:${ONNXRUNTIME_LIB_DIR}"
  )
endif()

# ------------------------------------------------------------------------------
# Standalone C++ CLI
# ------------------------------------------------------------------------------
if(AETHERTTS_BUILD_CLI)
  add_executable(aethertts_cli cli/aethertts_cli.cpp)
  if(AETHERTTS_BUILD_SHARED)
    target_link_libraries(aethertts_cli PRIVATE aethertts_c_api aethertts_core)
  else()
    target_sources(aethertts_cli PRIVATE src/c_api.cpp)
    target_link_libraries(aethertts_cli PRIVATE aethertts_core)
  endif()
  set_target_properties(aethertts_cli PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}:${ONNXRUNTIME_LIB_DIR}"
  )
endif()

# ------------------------------------------------------------------------------
# Unit & Integration Tests
# ------------------------------------------------------------------------------
if(AETHERTTS_BUILD_TESTS)
  add_executable(aethertts_tests tests/test_aethertts.cpp)
  if(AETHERTTS_BUILD_SHARED)
    target_link_libraries(aethertts_tests PRIVATE aethertts_c_api aethertts_core)
  else()
    target_sources(aethertts_tests PRIVATE src/c_api.cpp)
    target_link_libraries(aethertts_tests PRIVATE aethertts_core)
  endif()
  set_target_properties(aethertts_tests PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}:${ONNXRUNTIME_LIB_DIR}"
  )
endif()
