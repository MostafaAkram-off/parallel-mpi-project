#pragma once
#include <mpi.h>

// ─────────────────────────────────────────────────────────────────
//  Deadlock Demonstration & Analysis
//
//  SCENARIO (would deadlock):
//    Process 0: MPI_Send → 1   (large msg, blocks until P1 recvs)
//    Process 1: MPI_Send → 0   (large msg, blocks until P0 recvs)
//    ► Both processes are stuck waiting — DEADLOCK.
//
//  WHY IT HAPPENS:
//    MPI_Send with a large message is blocking: it does not return
//    until the matching MPI_Recv has been posted on the other side.
//    If both P0 and P1 call MPI_Send before MPI_Recv, neither ever
//    posts the Recv — circular wait → deadlock.
//
//  WHEN IT HAPPENS:
//    Always when the message is large enough to overflow MPI's
//    internal eager buffer (~a few KB).  Small messages may be
//    buffered transparently, hiding the deadlock.
//
//  FIX OPTIONS (implemented below):
//    A. Use MPI_Sendrecv  — atomic send+receive, no circular wait.
//    B. Alternate order   — even ranks Send first, odd ranks Recv
//                           first, breaking the circular dependency.
// ─────────────────────────────────────────────────────────────────

// Run the FIXED version and print explanation (requires >= 2 procs)
void run_deadlock_demo(int rank, int size);
