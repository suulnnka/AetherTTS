cmake_minimum_required(VERSION 3.16)
project(aethertts_node LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Auto-detect Node.js include directory (node_api.h)
set(NODE_INCLUDE_DIR "" CACHE PATH "Directory containing node_api.h")
if(NOT NODE_INCLUDE_DIR)
  execute_process(
    COMMAND node -p "require('path').join(process.execPath, '..', '..', 'include', 'node')"
    OUTPUT_VARIABLE _NODE_INC_DETECTED
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _NODE_RES
  )
  if(_NODE_RES EQUAL 0 AND EXISTS "${_NODE_INC_DETECTED}/node_api.h")
    set(NODE_INCLUDE_DIR "${_NODE_INC_DETECTED}")
  endif()
endif()

if(NOT NODE_INCLUDE_DIR OR NOT EXISTS "${NODE_INCLUDE_DIR}/node_api.h")
  message(FATAL_ERROR "Could not locate node_api.h. Pass -DNODE_INCLUDE_DIR=/path/to/include/node")
endif()

# Locate libaethertts_c_api built by ../../cpp/build
set(AETHERTTS_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/build" CACHE PATH "Path containing libaethertts_c_api")
find_library(AETHERTTS_C_API_LIB
  NAMES aethertts_c_api libaethertts_c_api
  HINTS "${AETHERTTS_LIB_DIR}" "${AETHERTTS_LIB_DIR}/Release"
)
if(NOT AETHERTTS_C_API_LIB)
  message(FATAL_ERROR
    "Could not find libaethertts_c_api in ${AETHERTTS_LIB_DIR}.\n"
    "Please build the C++ core first: cmake -S cpp -B cpp/build && cmake --build cpp/build -j"
  )
endif()

get_filename_component(_AETHER_LIB_DIR "${AETHERTTS_C_API_LIB}" DIRECTORY)

add_library(aethertts_node SHARED src/addon.c)
set_target_properties(aethertts_node PROPERTIES
  PREFIX ""
  SUFFIX ".node"
  BUILD_RPATH "${_AETHER_LIB_DIR}"
  INSTALL_RPATH "$ORIGIN:${_AETHER_LIB_DIR}"
)

target_include_directories(aethertts_node PRIVATE
  "${NODE_INCLUDE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/include"
)
target_link_libraries(aethertts_node PRIVATE ${AETHERTTS_C_API_LIB})

if(APPLE)
  target_link_options(aethertts_node PRIVATE "-undefined" "dynamic_lookup")
endif()
if(NOT MSVC)
  target_compile_options(aethertts_node PRIVATE -Wall -Wextra -O3)
endif()
