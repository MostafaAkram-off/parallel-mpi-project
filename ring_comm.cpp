#include "ring_comm.h"
#include "utils.h"
#include <iostream>
#include <vector>
#include <numeric>

// ────────────────────────────────────────────────────────────────
//  Demo 1 - Token ring
//  Rank 0 starts with token = 0.
//  Each hop increments the token by 1.
//  After N hops the token should equal N (number of processes).
// ────────────────────────────────────────────────────────────────
void run_ring_token(int rank, int size) {
    print_section(rank, "Ring Communication  (MPI_Sendrecv token ring)");

    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;

    int token = (rank == 0) ? 0 : -1;

    double t_start = MPI_Wtime();

    // ════════════════════════════════════════════════════════════
    //  RING COMMUNICATION PATTERN
    //
    //  MPI_Sendrecv sends and receives in a single call, so there
    //  is no risk of deadlock even though every process does both
    //  simultaneously.  This is the canonical ring-pass idiom.
    //
    //  Steps:
    //    1. Rank 0 sends token = 0 to rank 1.
    //    2. Each rank receives, increments, forwards.
    //    3. After `size` hops the token returns to rank 0.
    // ════════════════════════════════════════════════════════════
    for (int hop = 0; hop < size; hop++) {
        int recv_val = -1;
        MPI_Sendrecv(&token,    1, MPI_INT, next, hop,
                     &recv_val, 1, MPI_INT, prev, hop,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        token = recv_val + 1;
    }

    double t_end = MPI_Wtime();

    // After `size` hops every process has token == size
    if (rank == 0) {
        std::cout << "Processes : " << size << "\n";
        std::cout << "Token val : " << token
                  << "  (expected " << size << ")\n";
        std::cout << "Time      : " << (t_end - t_start) << " s\n";
        std::cout << (token == size ? "[OK] Ring token correct!\n"
                                   : "[FAIL] Unexpected token value\n");
    }
}

// ────────────────────────────────────────────────────────────────
//  Demo 2 - Ring reduce (pipeline accumulation)
//  Each process holds a local array filled with its rank value.
//  The array circulates the ring; each process adds its own data.
//  After one full traversal rank 0 holds the element-wise sum
//  of all ranks: expected sum = 0+1+2+…+(size-1).
// ────────────────────────────────────────────────────────────────
void run_ring_reduce(int rank, int size, int data_size) {
    print_section(rank, "Ring Reduce  (pipeline accumulation)");

    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;

    // acc = running sum (starts with own rank value)
    // fwd = what to forward next hop - KEY: always forward what was
    //       RECEIVED (not the accumulated sum), so each process's
    //       contribution travels around the ring exactly once.
    std::vector<double> acc(data_size, (double)rank);
    std::vector<double> fwd(data_size, (double)rank);
    std::vector<double> recv_buf(data_size, 0.0);

    double t_start = MPI_Wtime();

    for (int hop = 0; hop < size - 1; hop++) {
        MPI_Sendrecv(fwd.data(),      data_size, MPI_DOUBLE, next, hop,
                     recv_buf.data(), data_size, MPI_DOUBLE, prev, hop,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (int i = 0; i < data_size; i++) {
            acc[i] += recv_buf[i];   // accumulate into sum
            fwd[i]  = recv_buf[i];   // forward only what was received
        }
    }

    double t_end = MPI_Wtime();

    if (rank == 0) {
        double expected = (double)(size - 1) * size / 2.0;   // sum 0..size-1
        double got      = acc[0];
        std::cout << "Data size : " << data_size << " doubles\n";
        std::cout << "Processes : " << size << "\n";
        std::cout << "Sum[0]    : " << got
                  << "  (expected " << expected << ")\n";
        std::cout << "Time      : " << (t_end - t_start) << " s\n";
        std::cout << (std::abs(got - expected) < 1e-6
                      ? "[OK] Ring reduce correct!\n"
                      : "[FAIL] Incorrect result\n");
    }
}
