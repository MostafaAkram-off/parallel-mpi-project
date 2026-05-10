#pragma once
#include <mpi.h>

// ─────────────────────────────────────────────────────────────────
//  Ring Communication — Additional Pattern
//
//  Each process passes a token to (rank+1) % size and receives
//  from (rank-1+size) % size.  MPI_Sendrecv is used to perform
//  the send and receive atomically, which guarantees deadlock-free
//  operation in a ring topology.
//
//  Two demos:
//    run_ring_token  – a single integer token circulates the ring
//    run_ring_reduce – each process contributes data; after one
//                     full traversal rank 0 holds the running sum
// ─────────────────────────────────────────────────────────────────

void run_ring_token (int rank, int size);
void run_ring_reduce(int rank, int size, int data_size = 256);
