#include "heat_diffusion.h"
#include "utils.h"
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>

// ─── helper: compute how many rows this rank owns ───────────────
static int local_rows(int rank, int size, int total_rows) {
    return total_rows / size + (rank < total_rows % size ? 1 : 0);
}
static int row_offset(int rank, int size, int total_rows) {
    int base = total_rows / size;
    int extra = total_rows % size;
    return rank * base + std::min(rank, extra);
}

// ────────────────────────────────────────────────────────────────
void run_heat_diffusion(int rank, int size,
                        int grid_rows, int grid_cols,
                        int iterations) {

    print_section(rank, "Heat Diffusion  (Blocking MPI_Send/MPI_Recv)");

    int my_rows  = local_rows(rank, size, grid_rows);
    int my_start = row_offset(rank, size, grid_rows);   // global first row index

    int prev = rank - 1;   // neighbour above  (-1 if none)
    int next = rank + 1;   // neighbour below  (size if none)
    if (next >= size) next = -1;

    // Allocate local grid with ghost rows at index 0 (top ghost)
    // and index my_rows+1 (bottom ghost).
    // Real rows: indices 1 … my_rows
    int buf_rows = my_rows + 2;
    std::vector<double> grid(buf_rows * grid_cols, 0.0);
    std::vector<double> new_grid(buf_rows * grid_cols, 0.0);

    // ── Initialise boundary and interior values ──────────────────
    for (int li = 1; li <= my_rows; li++) {
        int gi = my_start + li - 1;   // global row index
        for (int j = 0; j < grid_cols; j++) {
            if (gi == 0) {
                grid[li * grid_cols + j] = 100.0;      // top hot wall
            } else if (gi == grid_rows - 1 || j == 0 || j == grid_cols - 1) {
                grid[li * grid_cols + j] = 0.0;        // cold walls
            } else {
                // linear temperature gradient as initial guess
                grid[li * grid_cols + j] =
                    100.0 * (1.0 - (double)gi / (grid_rows - 1));
            }
        }
    }

    MPI_Status status;
    double t_start = MPI_Wtime();

    // ── Main iteration loop ──────────────────────────────────────
    for (int iter = 0; iter < iterations; iter++) {

        // ══════════════════════════════════════════════════════════
        //  BLOCKING COMMUNICATION - odd-even ordering to avoid
        //  deadlocks when all processes call Send simultaneously.
        //
        //  Rule:
        //   Even ranks: Send first > then Recv
        //   Odd  ranks: Recv first > then Send
        //
        //  This guarantees that for every Send there is a matching
        //  Recv already posted, so no process blocks indefinitely.
        // ══════════════════════════════════════════════════════════

        // --- Exchange BOTTOM ghost (send my last real row to next) ---
        if (rank % 2 == 0) {
            if (next != -1) {
                MPI_Send(&grid[my_rows * grid_cols], grid_cols, MPI_DOUBLE,
                         next, 0, MPI_COMM_WORLD);
                MPI_Recv(&grid[(my_rows + 1) * grid_cols], grid_cols, MPI_DOUBLE,
                         next, 1, MPI_COMM_WORLD, &status);
            }
            if (prev != -1) {
                MPI_Send(&grid[1 * grid_cols], grid_cols, MPI_DOUBLE,
                         prev, 2, MPI_COMM_WORLD);
                MPI_Recv(&grid[0], grid_cols, MPI_DOUBLE,
                         prev, 3, MPI_COMM_WORLD, &status);
            }
        } else {
            if (prev != -1) {
                MPI_Recv(&grid[0], grid_cols, MPI_DOUBLE,
                         prev, 0, MPI_COMM_WORLD, &status);
                MPI_Send(&grid[1 * grid_cols], grid_cols, MPI_DOUBLE,
                         prev, 1, MPI_COMM_WORLD);
            }
            if (next != -1) {
                MPI_Recv(&grid[(my_rows + 1) * grid_cols], grid_cols, MPI_DOUBLE,
                         next, 2, MPI_COMM_WORLD, &status);
                MPI_Send(&grid[my_rows * grid_cols], grid_cols, MPI_DOUBLE,
                         next, 3, MPI_COMM_WORLD);
            }
        }

        // ── Apply Jacobi stencil ─────────────────────────────────
        for (int li = 1; li <= my_rows; li++) {
            int gi = my_start + li - 1;
            for (int j = 0; j < grid_cols; j++) {
                // Keep boundary cells fixed
                if (gi == 0 || gi == grid_rows - 1 ||
                    j  == 0 || j  == grid_cols - 1) {
                    new_grid[li * grid_cols + j] = grid[li * grid_cols + j];
                } else {
                    new_grid[li * grid_cols + j] = 0.25 * (
                        grid[(li - 1) * grid_cols + j] +
                        grid[(li + 1) * grid_cols + j] +
                        grid[li * grid_cols + j - 1] +
                        grid[li * grid_cols + j + 1]
                    );
                }
            }
        }
        std::swap(grid, new_grid);
    }

    double t_end = MPI_Wtime();

    // ── Gather full grid at rank 0 ───────────────────────────────
    std::vector<int> recv_counts(size), displacements(size);
    for (int r = 0; r < size; r++) {
        recv_counts[r]  = local_rows(r, size, grid_rows) * grid_cols;
        displacements[r] = row_offset(r, size, grid_rows) * grid_cols;
    }

    // Extract real rows (strip ghost padding) into contiguous buffer
    std::vector<double> my_real(my_rows * grid_cols);
    for (int li = 0; li < my_rows; li++)
        for (int j = 0; j < grid_cols; j++)
            my_real[li * grid_cols + j] = grid[(li + 1) * grid_cols + j];

    std::vector<double> full_grid;
    if (rank == 0) full_grid.resize(grid_rows * grid_cols);

    MPI_Gatherv(my_real.data(), my_rows * grid_cols, MPI_DOUBLE,
                full_grid.data(), recv_counts.data(), displacements.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ── Print results (rank 0 only) ──────────────────────────────
    if (rank == 0) {
        std::cout << "Grid size  : " << grid_rows << " x " << grid_cols << "\n";
        std::cout << "Iterations : " << iterations << "\n";
        std::cout << "Processes  : " << size       << "\n";
        std::cout << "Time       : " << (t_end - t_start) << " s\n";
        std::cout << "Top-left   T= " << full_grid[0]                              << "\n";
        std::cout << "Center     T= " << full_grid[(grid_rows/2)*grid_cols + grid_cols/2] << "\n";
        std::cout << "Bot-right  T= " << full_grid[(grid_rows-1)*grid_cols + grid_cols-1] << "\n";

        // Save result to file
        write_matrix_to_file("data/heat_result.txt", full_grid, grid_rows, grid_cols);
        std::cout << "Result saved > data/heat_result.txt\n";
    }
}
