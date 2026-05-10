#include "matrix_mult.h"
#include "utils.h"
#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>

// ─── helpers ────────────────────────────────────────────────────
static int local_rows_mm(int rank, int size, int total) {
    return total / size + (rank < total % size ? 1 : 0);
}
static int row_offset_mm(int rank, int size, int total) {
    int base = total / size, extra = total % size;
    return rank * base + std::min(rank, extra);
}

// ─── core: distribute > compute > non-blocking gather ───────────
static void run_core(int rank, int size,
                     int M, int K, int N,
                     std::vector<double>& A,   // filled only at rank 0
                     std::vector<double>& B,   // empty at rank 0, filled after Bcast
                     std::vector<double>& C) { // result at rank 0

    // 1. Broadcast matrix B to every process
    MPI_Bcast(B.data(), K * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 2. Scatter rows of A  (supports uneven sizes via Scatterv)
    std::vector<int> send_counts(size), send_disp(size);
    for (int r = 0; r < size; r++) {
        send_counts[r] = local_rows_mm(r, size, M) * K;
        send_disp[r]   = row_offset_mm(r, size, M) * K;
    }
    int my_rows = local_rows_mm(rank, size, M);
    std::vector<double> local_A(my_rows * K);

    MPI_Scatterv(rank == 0 ? A.data() : nullptr,
                 send_counts.data(), send_disp.data(), MPI_DOUBLE,
                 local_A.data(), my_rows * K, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    // 3. Local multiplication: local_C = local_A * B
    std::vector<double> local_C(my_rows * N, 0.0);

    double t_compute = MPI_Wtime();

    for (int i = 0; i < my_rows; i++)
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++)
                sum += local_A[i * K + k] * B[k * N + j];
            local_C[i * N + j] = sum;
        }

    double t_compute_end = MPI_Wtime();

    // ════════════════════════════════════════════════════════════
    //  NON-BLOCKING COMMUNICATION - gather results at rank 0
    //
    //  Each worker (rank ≥ 1) posts a non-blocking MPI_Isend.
    //  Rank 0 posts non-blocking MPI_Irecv for every worker and
    //  copies its own slice directly.
    //  MPI_Waitall synchronises all pending operations.
    //
    //  Advantage: rank 0 can overlap its own copy with network
    //  transfers happening in the background.
    // ════════════════════════════════════════════════════════════

    double t_comm = MPI_Wtime();

    if (rank == 0) {
        // Copy rank-0 slice
        int offset0 = row_offset_mm(0, size, M) * N;
        std::copy(local_C.begin(), local_C.end(), C.begin() + offset0);

        // Post non-blocking receives for all workers
        std::vector<MPI_Request> reqs(size - 1, MPI_REQUEST_NULL);
        for (int src = 1; src < size; src++) {
            int src_rows   = local_rows_mm(src, size, M);
            int src_offset = row_offset_mm(src, size, M) * N;
            MPI_Irecv(C.data() + src_offset, src_rows * N, MPI_DOUBLE,
                      src, 99, MPI_COMM_WORLD, &reqs[src - 1]);
        }
        MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);

    } else {
        // Non-blocking send to rank 0
        MPI_Request req;
        MPI_Isend(local_C.data(), my_rows * N, MPI_DOUBLE,
                  0, 99, MPI_COMM_WORLD, &req);
        MPI_Wait(&req, MPI_STATUS_IGNORE);
    }

    double t_end = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Matrix size : A(" << M << "x" << K
                  << ") * B(" << K << "x" << N << ")\n";
        std::cout << "Processes   : " << size << "\n";
        std::cout << "Compute time: " << (t_compute_end - t_compute) << " s\n";
        std::cout << "Comm time   : " << (t_end - t_comm)     << " s\n";
        std::cout << "Total time  : " << (t_end - t_compute)  << " s\n";
        if (M > 0 && N > 0 && !C.empty()) {
            std::cout << "C[0][0]     = " << C[0]                        << "\n";
            std::cout << "C[" << M-1 << "][" << N-1 << "] = "
                      << C[(long long)(M-1)*N + N-1]                     << "\n";
        }
    }
}

// ── Public: in-memory (random data) ─────────────────────────────
void run_matrix_multiplication(int rank, int size, int M, int K, int N) {
    print_section(rank, "Matrix Multiplication  (Non-Blocking MPI_Isend/Irecv)");

    std::vector<double> A, B(K * N), C;

    if (rank == 0) {
        A.resize((long long)M * K);
        C.resize((long long)M * N, 0.0);
        // Fill A and B with simple deterministic values
        for (long long i = 0; i < M * K; i++) A[i] = (double)(i % 7 + 1);
        for (long long i = 0; i < K * N; i++) B[i] = (double)(i % 5 + 1);
    }

    run_core(rank, size, M, K, N, A, B, C);

    if (rank == 0) {
        write_matrix_to_file("data/matrix_C.txt", C, M, N);
        std::cout << "Result saved > data/matrix_C.txt\n";
    }
}

// ── Public: file-based (big data) ───────────────────────────────
void run_matrix_multiplication_from_files(int rank, int size,
                                          const std::string& file_a,
                                          const std::string& file_b) {
    print_section(rank, "Matrix Multiplication from Files  (Big Data)");

    int M = 0, K1 = 0, K2 = 0, N = 0;
    std::vector<double> A, B, C;

    int load_ok = 1;
    if (rank == 0) {
        A = read_matrix_from_file(file_a, M, K1);
        B = read_matrix_from_file(file_b, K2, N);
        if (M == 0 || K1 == 0 || K2 == 0 || N == 0) {
            std::cerr << "[matrix_mult] ERROR: Could not load matrix files.\n";
            std::cerr << "  Make sure to run from the project folder, not from bin/\n";
            load_ok = 0;
        } else if (K1 != K2) {
            std::cerr << "[matrix_mult] Dimension mismatch: A cols="
                      << K1 << " != B rows=" << K2 << "\n";
            load_ok = 0;
        } else {
            C.resize((long long)M * N, 0.0);
            std::cout << "Loaded A(" << M << "x" << K1
                      << ") and B(" << K2 << "x" << N << ") from files\n";
        }
    }
    // Tell all processes if loading failed
    MPI_Bcast(&load_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!load_ok) {
        if (rank == 0) std::cout << "[Skipping file-based multiply - files not found]\n";
        return;
    }

    // Broadcast dimensions
    int dims[3] = {M, K1, N};
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    M = dims[0]; int K = dims[1]; N = dims[2];

    if (rank != 0) B.resize((long long)K * N);

    run_core(rank, size, M, K, N, A, B, C);

    if (rank == 0) {
        write_matrix_to_file("data/matrix_C_big.txt", C, M, N);
        std::cout << "Result saved > data/matrix_C_big.txt\n";
    }
}
