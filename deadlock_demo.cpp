#include "deadlock_demo.h"
#include "utils.h"
#include <iostream>
#include <vector>

// --- Print the deadlock explanation (rank 0 only) ---------------
static void print_deadlock_explanation(int rank) {
    if (rank != 0) return;
    std::cout << R"(
  +---------------------------------------------------------+
  |              DEADLOCK SCENARIO ANALYSIS                 |
  +---------------------------------------------------------+
  | BUGGY CODE (do NOT run):                               |
  |                                                         |
  |   if (rank == 0) {                                      |
  |     MPI_Send(&data, N, MPI_INT, 1, 0, WORLD); // BLOCK |
  |     MPI_Recv(&data, N, MPI_INT, 1, 0, WORLD, &s);      |
  |   } else if (rank == 1) {                               |
  |     MPI_Send(&data, N, MPI_INT, 0, 0, WORLD); // BLOCK |
  |     MPI_Recv(&data, N, MPI_INT, 0, 0, WORLD, &s);      |
  |   }                                                     |
  +---------------------------------------------------------+
  | WHY IT DEADLOCKS:                                       |
  |  - P0 calls MPI_Send to P1  > blocks (P1 hasn't Recv'd)|
  |  - P1 calls MPI_Send to P0  > blocks (P0 hasn't Recv'd)|
  |  - Both are stuck waiting   > circular wait = DEADLOCK  |
  +---------------------------------------------------------+
  | WHEN IT OCCURS:                                         |
  |  - Message size > MPI eager buffer (~4–16 KB)           |
  |  - With small msgs MPI may buffer silently (lucky!)     |
  |  - Reliable deadlock with MSG_SIZE = 100,000 ints       |
  +---------------------------------------------------------+
  | TWO FIXES DEMONSTRATED BELOW:                           |
  |  Fix A - MPI_Sendrecv (send+recv in one atomic call)    |
  |  Fix B - Alternate order (even=Send first, odd=Recv 1st)|
  +---------------------------------------------------------+
)";
}

// --- Fix A: MPI_Sendrecv -----------------------------------------
static void fix_a_sendrecv(int rank, int size) {
    if (rank >= 2) return;    // only ranks 0 and 1 participate

    const int N = 100000;
    std::vector<int> send_data(N, rank);
    std::vector<int> recv_data(N, -1);

    int partner = 1 - rank;  // 0↔1

    double t = MPI_Wtime();

    // MPI_Sendrecv posts send AND recv simultaneously > no deadlock
    MPI_Sendrecv(send_data.data(), N, MPI_INT, partner, 10,
                 recv_data.data(), N, MPI_INT, partner, 10,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    t = MPI_Wtime() - t;

    if (rank == 0) {
        std::cout << "\n[Fix A - MPI_Sendrecv]\n";
        std::cout << "  Sent " << N << " ints to P1, received from P1\n";
        std::cout << "  recv_data[0] = " << recv_data[0]
                  << "  (expected 1)\n";
        std::cout << "  Time: " << t << " s\n";
        std::cout << "  [OK] No deadlock!\n";
    }
}

// --- Fix B: Alternate send/recv order ---------------------------
static void fix_b_alternate(int rank, int size) {
    if (rank >= 2) return;

    const int N = 100000;
    std::vector<int> send_data(N, rank);
    std::vector<int> recv_data(N, -1);

    int partner = 1 - rank;
    MPI_Status st;

    double t = MPI_Wtime();

    if (rank % 2 == 0) {
        // Even rank: Send first, then Recv
        MPI_Send(send_data.data(), N, MPI_INT, partner, 20, MPI_COMM_WORLD);
        MPI_Recv(recv_data.data(), N, MPI_INT, partner, 20, MPI_COMM_WORLD, &st);
    } else {
        // Odd rank: Recv first, then Send  > breaks circular wait
        MPI_Recv(recv_data.data(), N, MPI_INT, partner, 20, MPI_COMM_WORLD, &st);
        MPI_Send(send_data.data(), N, MPI_INT, partner, 20, MPI_COMM_WORLD);
    }

    t = MPI_Wtime() - t;

    if (rank == 0) {
        std::cout << "\n[Fix B - Alternate Send/Recv order]\n";
        std::cout << "  recv_data[0] = " << recv_data[0]
                  << "  (expected 1)\n";
        std::cout << "  Time: " << t << " s\n";
        std::cout << "  [OK] No deadlock!\n";
    }
}

// --- Public entry point ------------------------------------------
void run_deadlock_demo(int rank, int size) {
    print_section(rank, "Deadlock Analysis & Fix");

    if (size < 2) {
        if (rank == 0)
            std::cout << "[deadlock_demo] Need at least 2 processes.\n";
        return;
    }

    print_deadlock_explanation(rank);
    MPI_Barrier(MPI_COMM_WORLD);

    fix_a_sendrecv(rank, size);
    MPI_Barrier(MPI_COMM_WORLD);

    fix_b_alternate(rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
}
