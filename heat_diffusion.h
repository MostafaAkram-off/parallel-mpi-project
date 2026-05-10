#pragma once
#include <mpi.h>

// ─────────────────────────────────────────────────────────────────
//  Heat Diffusion (2D Stencil) — Category A: Grid/Spatial
//
//  Communication strategy: BLOCKING  (MPI_Send / MPI_Recv)
//
//  The 2D grid is partitioned row-wise across all MPI processes.
//  Each process owns a horizontal strip plus two "ghost rows"
//  (one from the process above, one from the process below).
//  Ghost rows are exchanged every iteration using blocking sends
//  and receives ordered in an odd-even pattern to avoid deadlocks.
//
//  Stencil (Jacobi):
//      u_new[i][j] = 0.25 * ( u[i-1][j] + u[i+1][j]
//                            + u[i][j-1] + u[i][j+1] )
//
//  Boundary conditions:
//      top row    → 100.0  (hot plate)
//      other edges→   0.0  (cold walls)
// ─────────────────────────────────────────────────────────────────

void run_heat_diffusion(int rank, int size,
                        int grid_rows, int grid_cols,
                        int iterations);
