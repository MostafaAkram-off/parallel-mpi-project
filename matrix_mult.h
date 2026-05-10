#pragma once
#include <string>
#include <mpi.h>

// ─────────────────────────────────────────────────────────────────
//  Matrix Multiplication — Category B: Data / Computation
//
//  Communication strategy: NON-BLOCKING  (MPI_Isend / MPI_Irecv)
//
//  Algorithm:
//    1. Rank 0 reads A (M×K) and B (K×N) from files (big data).
//    2. B is broadcast to all ranks (MPI_Bcast – collective).
//    3. Rows of A are scattered to all ranks (MPI_Scatterv).
//    4. Each rank computes its local C = local_A * B.
//    5. Results are gathered back at rank 0 using
//       NON-BLOCKING MPI_Isend / MPI_Irecv + MPI_Waitall.
//
//  Supports uneven row distribution (M not divisible by size).
// ─────────────────────────────────────────────────────────────────

// In-memory version (generates random matrices internally)
void run_matrix_multiplication(int rank, int size,
                               int M, int K, int N);

// File-based version (loads large matrices from disk)
void run_matrix_multiplication_from_files(int rank, int size,
                                          const std::string& file_a,
                                          const std::string& file_b);
