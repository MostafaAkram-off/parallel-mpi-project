#include "utils.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <algorithm>

double get_time() {
    return MPI_Wtime();
}

void generate_matrix_file(const std::string& filename, int rows, int cols,
                          double min_val, double max_val) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "[utils] Cannot open file for writing: " << filename << "\n";
        return;
    }
    file << rows << " " << cols << "\n";
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(min_val, max_val);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file << std::fixed << std::setprecision(4) << dist(rng);
            if (j < cols - 1) file << " ";
        }
        file << "\n";
    }
    file.close();
    std::cout << "[utils] Generated " << filename << " (" << rows << "x" << cols << ")\n";
}

std::vector<double> read_matrix_from_file(const std::string& filename,
                                          int& rows, int& cols) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "[utils] Cannot open file: " << filename << "\n";
        rows = cols = 0;
        return {};
    }
    file >> rows >> cols;
    std::vector<double> matrix(rows * cols);
    for (int i = 0; i < rows * cols; i++) file >> matrix[i];
    file.close();
    return matrix;
}

void write_matrix_to_file(const std::string& filename,
                          const std::vector<double>& matrix,
                          int rows, int cols) {
    std::ofstream file(filename);
    file << rows << " " << cols << "\n";
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file << std::fixed << std::setprecision(4) << matrix[i * cols + j];
            if (j < cols - 1) file << " ";
        }
        file << "\n";
    }
    file.close();
}

void print_matrix(const std::vector<double>& matrix, int rows, int cols,
                  const std::string& name) {
    std::cout << "\n=== " << name << " (" << rows << "x" << cols << ") ===\n";
    int max_r = std::min(rows, 6);
    int max_c = std::min(cols, 6);
    for (int i = 0; i < max_r; i++) {
        for (int j = 0; j < max_c; j++)
            std::cout << std::fixed << std::setprecision(2)
                      << std::setw(8) << matrix[i * cols + j];
        if (max_c < cols) std::cout << "  ...";
        std::cout << "\n";
    }
    if (max_r < rows) std::cout << "  ...\n";
}

void print_section(int rank, const std::string& title) {
    if (rank != 0) return;
    int w = 58;
    std::string bar(w, '=');
    std::cout << "\n" << bar << "\n";
    int pad = (w - (int)title.size()) / 2;
    std::cout << std::string(pad, ' ') << title << "\n";
    std::cout << bar << "\n";
}
