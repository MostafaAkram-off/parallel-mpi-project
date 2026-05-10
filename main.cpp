// =================================================================
//  Advanced Parallel Grid Processing with MPI
//  Fayoum University – Parallel Computing Project 2026
//
//  Algorithms implemented:
//    - Heat Diffusion   (Category A – Grid/Spatial)    – Blocking
//    - Matrix Multiply  (Category B – Data/Computation) – Non-Blocking
//
//  Communication patterns:
//    1. Blocking    (MPI_Send / MPI_Recv)   - Heat Diffusion ghost exchange
//    2. Non-Blocking(MPI_Isend / MPI_Irecv) - Matrix Multiply gather
//    3. Ring        (MPI_Sendrecv)           - Token ring & pipeline reduce
//
//  Other MPI features:
//    - MPI_Comm_split  - organises processes into logical sub-groups
//    - MPI_Bcast       - broadcast B matrix & algorithm choice
//    - MPI_Scatterv    - distribute uneven row chunks
//    - MPI_Gatherv     - collect uneven row results
//    - MPI_Barrier     - synchronisation checkpoints
//    - MPI_Wtime       - high-resolution timing
//
//  Usage:
//    mpirun -np <N> ./parallel_grid [choice]
//    choice:
//      1 – Heat Diffusion
//      2 – Matrix Multiplication (in-memory)
//      3 – Matrix Multiplication (from files, big data)
//      4 – Ring Communication demos
//      5 – Deadlock demo & fixes
//      6 – Run ALL  (benchmark)
// =================================================================

#include <mpi.h>
#include <iostream>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <filesystem>

#include "utils.h"
#include "heat_diffusion.h"
#include "matrix_mult.h"
#include "ring_comm.h"
#include "deadlock_demo.h"

// ─── Menu ─────────────────────────────────────────────────────────
static void print_menu(int rank) {
    if (rank != 0) return;
    std::cout << "\n  Select an option:\n";
    std::cout << "  1. Heat Diffusion        (blocking comm)\n";
    std::cout << "  2. Matrix Multiplication (non-blocking, in-memory)\n";
    std::cout << "  3. Matrix Multiplication (non-blocking, big-data files)\n";
    std::cout << "  4. Ring Communication    (MPI_Sendrecv demos)\n";
    std::cout << "  5. Deadlock Demo & Fixes\n";
    std::cout << "  6. Run ALL (full benchmark)\n";
    std::cout << "  0. Exit\n";
    std::cout << "  Choice: ";
}

// ─── MPI_Comm_split demonstration ─────────────────────────────────
static void demo_comm_split(int rank, int size) {
    // ---------------------------------------------------------------
    //  PROCESS ORGANISATION with MPI_Comm_split
    //
    //  We divide all processes into two logical groups:
    //    Group 0 (color=0): even ranks > "Grid workers"
    //    Group 1 (color=1): odd  ranks > "Data workers"
    //
    //  Each group gets its own communicator (sub_comm).
    //  Inside sub_comm, ranks are renumbered 0, 1, 2, …
    //  This models independent parallel stages or pipeline segments.
    // ---------------------------------------------------------------

    int color = rank % 2;      // 0 = Grid, 1 = Data
    MPI_Comm sub_comm;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &sub_comm);

    int sub_rank, sub_size;
    MPI_Comm_rank(sub_comm, &sub_rank);
    MPI_Comm_size(sub_comm, &sub_size);

    // Each sub-group can now coordinate independently
    // (e.g., sub-group 0 could run heat diffusion in parallel
    //  while sub-group 1 runs matrix multiplication)

    if (rank == 0) {
        std::cout << "\n[Comm Split] Processes split into 2 groups:\n";
        std::cout << "  Group 0 (even ranks) > Grid   workers\n";
        std::cout << "  Group 1 (odd  ranks) > Data   workers\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Each process reports its group membership
    // (suppress output for large process counts to keep output clean)
    if (size <= 8) {
        std::cout << "  Global rank " << rank
                  << " > Group " << color
                  << ", sub-rank " << sub_rank
                  << "/" << sub_size << "\n";
        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Comm_free(&sub_comm);
}

// -----------------------------------------------------------------
//  MAIN
// -----------------------------------------------------------------
int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ── Fix working directory so "data/" folder is always found ───
    // The exe lives in bin/, but data/ is in the project root.
    // We move up one level automatically.
    if (rank == 0) {
        namespace fs = std::filesystem;
        fs::path exe_dir = fs::path(__FILE__).parent_path();
        // __FILE__ is the source file path; project root is its directory
        // Alternatively, just check and create data/ relative to exe
        fs::path data_dir = fs::current_path() / "data";
        if (!fs::exists(data_dir)) {
            // Try parent directory (in case running from bin/)
            fs::path parent_data = fs::current_path().parent_path() / "data";
            if (fs::exists(parent_data)) {
                fs::current_path(fs::current_path().parent_path());
            } else {
                fs::create_directories(data_dir);
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Demo MPI_Comm_split at startup
    demo_comm_split(rank, size);
    MPI_Barrier(MPI_COMM_WORLD);

    // ── Determine algorithm choice ─────────────────────────────────
    int choice = 6;   // default: run all

    if (argc > 1) {
        choice = std::atoi(argv[1]);
    } else {
        print_menu(rank);
        if (rank == 0) std::cin >> choice;
    }
    MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_total_start = MPI_Wtime();

    // ── Dispatch ───────────────────────────────────────────────────
    switch (choice) {

        case 1:
            run_heat_diffusion(rank, size, 512, 512, 200);
            break;

        case 2:
            run_matrix_multiplication(rank, size, 800, 800, 800);
            break;

        case 3:
            if (rank == 0) {
                // Generate big data files if they don't exist
                generate_matrix_file("data/matrix_A.txt", 600, 400);
                generate_matrix_file("data/matrix_B.txt", 400, 600);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            run_matrix_multiplication_from_files(rank, size,
                "data/matrix_A.txt", "data/matrix_B.txt");
            break;

        case 4:
            run_ring_token (rank, size);
            MPI_Barrier(MPI_COMM_WORLD);
            run_ring_reduce(rank, size, 512);
            break;

        case 5:
            run_deadlock_demo(rank, size);
            break;

        case 6: {
            // ── Full benchmark ─────────────────────────────────────
            if (rank == 0) std::cout << "\n>>> Full Benchmark - all algorithms <<<\n";

            // [1] Heat Diffusion
            run_heat_diffusion(rank, size, 256, 256, 100);
            MPI_Barrier(MPI_COMM_WORLD);

            // [2] Matrix Multiplication (in-memory)
            run_matrix_multiplication(rank, size, 400, 400, 400);
            MPI_Barrier(MPI_COMM_WORLD);

            // [3] Matrix Multiplication (big data files)
            if (rank == 0) {
                generate_matrix_file("data/matrix_A.txt", 400, 300);
                generate_matrix_file("data/matrix_B.txt", 300, 400);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            run_matrix_multiplication_from_files(rank, size,
                "data/matrix_A.txt", "data/matrix_B.txt");
            MPI_Barrier(MPI_COMM_WORLD);

            // [4] Ring communication
            run_ring_token (rank, size);
            MPI_Barrier(MPI_COMM_WORLD);
            run_ring_reduce(rank, size, 256);
            MPI_Barrier(MPI_COMM_WORLD);

            // [5] Deadlock demo
            run_deadlock_demo(rank, size);
            MPI_Barrier(MPI_COMM_WORLD);
            break;
        }

        case 0:
            break;

        default:
            if (rank == 0) std::cout << "Unknown option.\n";
    }

    double t_total_end = MPI_Wtime();

    if (rank == 0 && choice != 0) {
        print_section(rank, "Summary");
        std::cout << "Total wall-clock time : "
                  << (t_total_end - t_total_start) << " s\n";
        std::cout << "MPI processes used    : " << size << "\n";
    }

    MPI_Finalize();
    return 0;
}
