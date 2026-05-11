// Advanced Parallel Grid Processing with MPI
// Fayoum University - Parallel Computing Project 2026

#include <mpi.h>
#include <iostream>
#include <string>
#include <cstdlib>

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

// split processes into two groups and do a reduce inside each group
static void demo_comm_split(int rank, int size) {
    // even ranks = group 0, odd ranks = group 1
    int color = rank % 2;
    MPI_Comm sub_comm;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &sub_comm);

    int sub_rank, sub_size;
    MPI_Comm_rank(sub_comm, &sub_rank);
    MPI_Comm_size(sub_comm, &sub_size);

    // each group sums its ranks using MPI_Reduce on sub_comm
    int local_val = rank;
    int group_sum = 0;
    MPI_Reduce(&local_val, &group_sum, 1, MPI_INT, MPI_SUM, 0, sub_comm);

    // gather color and group_sum from all processes to rank 0
    // each process sends: [color, group_sum (only valid at sub_rank 0)]
    int my_info[2] = { color, (sub_rank == 0) ? group_sum : -1 };
    int all_info[2 * 64] = {};  // supports up to 64 processes
    MPI_Gather(my_info, 2, MPI_INT, all_info, 2, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "[Comm Split] Processes split into 2 groups:\n";
        // find the root of group 0 (sub_rank==0 in group 0 = global rank 0)
        // find the root of group 1 (sub_rank==0 in group 1 = first odd rank)
        for (int r = 0; r < size; r++) {
            int c   = all_info[r * 2 + 0];
            int gsum = all_info[r * 2 + 1];
            if (gsum != -1) {  // this is a group root
                std::cout << "  Group " << c
                          << " root=rank" << r
                          << "  rank-sum=" << gsum << "\n";
            }
        }
        std::cout.flush();
    }

    MPI_Comm_free(&sub_comm);
    MPI_Barrier(MPI_COMM_WORLD);
}

// -----------------------------------------------------------------
//  MAIN
// -----------------------------------------------------------------
int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

            // [0] Process organization demo
            demo_comm_split(rank, size);
            MPI_Barrier(MPI_COMM_WORLD);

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
