cmake_minimum_required(VERSION 3.20)
project(thesis_mpc_simulator LANGUAGES CXX)

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 OLD)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Common Homebrew prefixes. These are harmless on non-macOS systems and make
# Boost.JSON/NLopt discovery robust on both Apple Silicon and Intel Macs.
list(PREPEND CMAKE_PREFIX_PATH /opt/homebrew /usr/local)

find_package(Threads REQUIRED)
find_package(Boost 1.75 REQUIRED)

# Use NLopt's established SLSQP implementation for the nonlinear MPC.
# Homebrew installs under /opt/homebrew on Apple Silicon and /usr/local
# on Intel Macs, so those locations are included as explicit fallbacks.
find_package(NLopt CONFIG QUIET)
if(NOT TARGET NLopt::nlopt)
    find_path(NLOPT_INCLUDE_DIR
        NAMES nlopt.h
        HINTS /opt/homebrew/include /usr/local/include
    )
    find_library(NLOPT_LIBRARY
        NAMES nlopt
        HINTS /opt/homebrew/lib /usr/local/lib
    )
    if(NLOPT_INCLUDE_DIR AND NLOPT_LIBRARY)
        add_library(NLopt::nlopt UNKNOWN IMPORTED)
        set_target_properties(NLopt::nlopt PROPERTIES
            IMPORTED_LOCATION "${NLOPT_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${NLOPT_INCLUDE_DIR}"
        )
    endif()
endif()

if(NOT TARGET NLopt::nlopt)
    message(FATAL_ERROR
        "NLopt was not found. Install it with 'brew install nlopt' on macOS, "
        "then rerun CMake configuration.")
endif()

add_library(thesis_sim_core
    cpp/src/json_impl.cpp
    cpp/src/utility.cpp
    cpp/src/core.cpp
    cpp/src/passengers/alice.cpp
    cpp/src/passengers/bob.cpp
    cpp/src/passengers/zoey.cpp
    cpp/src/session.cpp
    cpp/src/recording.cpp
    cpp/src/cli.cpp
)
target_include_directories(thesis_sim_core PUBLIC cpp/include ${Boost_INCLUDE_DIRS})
target_link_libraries(thesis_sim_core PUBLIC Threads::Threads NLopt::nlopt)
if(MSVC)
    target_compile_options(thesis_sim_core PRIVATE /W4)
else()
    target_compile_options(thesis_sim_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(thesis_sim cpp/apps/thesis_sim_main.cpp)
target_link_libraries(thesis_sim PRIVATE thesis_sim_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(thesis_sim_smoke_test cpp/tests/smoke_test.cpp)
    target_link_libraries(thesis_sim_smoke_test PRIVATE thesis_sim_core)
    add_test(NAME thesis_sim_smoke_test COMMAND thesis_sim_smoke_test)
endif()

if(BUILD_TESTING)
    if(MSVC)
        target_compile_options(thesis_sim_smoke_test PRIVATE /UNDEBUG)
    else()
        target_compile_options(thesis_sim_smoke_test PRIVATE -UNDEBUG)
    endif()
    add_executable(replay tools/replay.cpp)
    target_link_libraries(replay PRIVATE thesis_sim_core)
endif()

if(BUILD_TESTING)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
    set_tests_properties(thesis_sim_smoke_test PROPERTIES
        ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
endif()
