cmake_minimum_required(VERSION 3.15)
project(parallel_grid CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Find MPI (works with both MS-MPI on Windows and OpenMPI on Linux) ──
find_package(MPI REQUIRED)

# ── Source files ────────────────────────────────────────────────────────
set(SOURCES
    main.cpp
    heat_diffusion.cpp
    matrix_mult.cpp
    ring_comm.cpp
    deadlock_demo.cpp
    utils.cpp
)

# ── Build executable ────────────────────────────────────────────────────
add_executable(parallel_grid ${SOURCES})

# ── Link MPI ────────────────────────────────────────────────────────────
target_include_directories(parallel_grid PRIVATE ${MPI_CXX_INCLUDE_DIRS})
target_link_libraries(parallel_grid PRIVATE ${MPI_CXX_LIBRARIES})
target_compile_options(parallel_grid PRIVATE ${MPI_CXX_COMPILE_FLAGS})

# ── Output binary to project root for easy access ───────────────────────
set_target_properties(parallel_grid PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

message(STATUS "MPI found: ${MPI_CXX_LIBRARIES}")
message(STATUS "MPI include: ${MPI_CXX_INCLUDE_DIRS}")
