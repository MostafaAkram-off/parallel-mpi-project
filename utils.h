#pragma once
#include <vector>
#include <string>
#include <mpi.h>

// ─────────────────────────────────────────────
//  Utility functions for the MPI project
// ─────────────────────────────────────────────

// High-resolution timer using MPI_Wtime
double get_time();

// Generate a random matrix file (rows x cols) at the given path
void generate_matrix_file(const std::string& filename, int rows, int cols,
                          double min_val = 0.0, double max_val = 10.0);

// Read a matrix from file; sets rows and cols, returns flat vector
std::vector<double> read_matrix_from_file(const std::string& filename,
                                          int& rows, int& cols);

// Write a matrix to file
void write_matrix_to_file(const std::string& filename,
                          const std::vector<double>& matrix,
                          int rows, int cols);

// Pretty-print (first 8x8 corner)
void print_matrix(const std::vector<double>& matrix, int rows, int cols,
                  const std::string& name = "Matrix");

// Print a separator banner (rank-0 only)
void print_section(int rank, const std::string& title);
