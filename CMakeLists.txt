cmake_minimum_required(VERSION 3.21)
project(omalift LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Qt Core and Gui only, for QImage: no Quick, no QML, no window.
find_package(Qt6 REQUIRED COMPONENTS Core Gui Test)

# Everything but main.cpp, shared by the command and the tests, so each source
# compiles once and a new file in src/ needs no line here.
file(GLOB omalift_sources CONFIGURE_DEPENDS src/*.cpp src/*.h)
list(REMOVE_ITEM omalift_sources ${CMAKE_SOURCE_DIR}/src/main.cpp)
add_library(omalift_core STATIC ${omalift_sources})
target_include_directories(omalift_core PUBLIC src)
target_link_libraries(omalift_core PUBLIC Qt6::Core Qt6::Gui)
target_compile_options(omalift_core PUBLIC -Wall -Wextra)

# MobileSAM runs through onnxruntime, which not every architecture packages
# yet. It is loaded at run time (src/segment.cpp says why), so only its
# headers are needed to build. OMALIFT_ONNX picks: AUTO (the default) uses
# them when they're found, ON fails the configure without them, OFF leaves
# onnxruntime out. Without it omalift builds, its pick and gate are tested,
# and it says it can't lift and why.
set(OMALIFT_ONNX AUTO CACHE STRING "Lift subjects with onnxruntime: AUTO, ON or OFF")
set_property(CACHE OMALIFT_ONNX PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${OMALIFT_ONNX}" omalift_onnx_choice)
if(NOT omalift_onnx_choice MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "OMALIFT_ONNX is AUTO, ON or OFF, not ${OMALIFT_ONNX}")
endif()
set(omalift_onnx 0)
if(NOT omalift_onnx_choice STREQUAL "OFF")
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime
            DOC "Folder holding onnxruntime's C and C++ API headers")
  if(ONNXRUNTIME_INCLUDE_DIR)
    set(omalift_onnx 1)
  elseif(omalift_onnx_choice STREQUAL "ON")
    message(FATAL_ERROR "OMALIFT_ONNX=ON, but onnxruntime's headers weren't found: set ONNXRUNTIME_INCLUDE_DIR")
  endif()
endif()
if(omalift_onnx)
  file(STRINGS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_c_api.h" omalift_onnx_api REGEX "^#define ORT_API_VERSION ")
  string(REGEX REPLACE "^#define ORT_API_VERSION +([0-9]+).*" "\\1" omalift_onnx_api "${omalift_onnx_api}")
  # The C++ wrapper is pointed at the API omalift loads, instead of linking it.
  target_compile_definitions(omalift_core PUBLIC OMALIFT_ONNX ORT_API_MANUAL_INIT)
  target_include_directories(omalift_core PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(omalift_core PUBLIC ${CMAKE_DL_LIBS})
  message(STATUS "Lifting subjects: onnxruntime 1.${omalift_onnx_api} or later, loaded at run time")
else()
  message(STATUS "Lifting subjects: off (onnxruntime's headers not found, or OMALIFT_ONNX=OFF)")
endif()

add_executable(omalift src/main.cpp)
target_link_libraries(omalift PRIVATE omalift_core)

enable_testing()
add_executable(omalift_tests tests/omalift_tests.cpp)
target_link_libraries(omalift_tests PRIVATE omalift_core Qt6::Test)
add_test(NAME omalift_tests COMMAND omalift_tests)

# The command is tested as a script uses it: the built binary, no display.
add_test(NAME cli_tests
  COMMAND python3 -m unittest discover -s ${CMAKE_SOURCE_DIR}/tests -p "test_*.py")
set_tests_properties(cli_tests PROPERTIES ENVIRONMENT "OMALIFT=$<TARGET_FILE:omalift>;OMALIFT_ONNX=${omalift_onnx};OMALIFT_FAKES=${CMAKE_BINARY_DIR}/fakes")

# Libraries by onnxruntime's name that omalift must refuse, each in a folder
# of its own for LD_LIBRARY_PATH.
if(omalift_onnx)
  foreach(fake no-api-base old)
    add_library(fake_onnxruntime_${fake} SHARED tests/fake_onnxruntime.cpp)
    set_target_properties(fake_onnxruntime_${fake} PROPERTIES OUTPUT_NAME onnxruntime PREFIX lib SUFFIX .so.1
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/fakes/${fake})
  endforeach()
  target_compile_definitions(fake_onnxruntime_no-api-base PRIVATE FAKE_NO_API_BASE)
endif()

include(GNUInstallDirs)
install(TARGETS omalift RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/omalift)
