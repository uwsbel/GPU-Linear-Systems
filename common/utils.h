/**
 * Shared Linear Solver Utilities
 *
 * Author(s): Ganesh Arivoli, Huzaifa Unjhawala
 * Email(s): arivoli@wisc.edu, unjhawala@wisc.edu
 *
 * This header provides shared utilities for reading the exported matrix and vectors
 * and for the error metrics used by both solver drivers.
 */
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

// Add CUDA compatibility
#ifdef __CUDACC__
#define UTILS_HOST_DEVICE __host__ __device__
#define UTILS_HOST __host__
#else
#define UTILS_HOST_DEVICE
#define UTILS_HOST
#endif

// Core types
struct ProblemFiles
{
    std::string matrix;
    std::string rhs;
    std::string dv;
    std::string dl;
};

template <typename T>
struct CsrMatrix
{
    std::vector<T> values;
    std::vector<int> row_offsets;
    std::vector<int> columns;
    int n = 0;
};

// Parsing helpers
inline bool tryParsePositiveInt(const std::string &value, int &parsed_value)
{
    try
    {
        parsed_value = std::stoi(value);
    }
    catch (...)
    {
        return false;
    }

    return parsed_value > 0;
}

// Files of one exported Newton system: <prefix>_Z.dat, <prefix>_rhs.dat, <prefix>_Dv.dat, <prefix>_Dl.dat
inline ProblemFiles problemFilesFromPrefix(const std::string &prefix)
{
    return {prefix + "_Z.dat", prefix + "_rhs.dat", prefix + "_Dv.dat", prefix + "_Dl.dat"};
}

// Matrix and vector I/O
template <typename T>
CsrMatrix<T> readMatrixCSR(const std::string &filename)
{
    std::ifstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error("Could not open file " + filename);
    }

    // Read all triplets first to determine matrix size
    std::vector<std::tuple<int, int, double>> triplets;
    int row, col;
    double value;
    int max_row = 0, max_col = 0;

    // Read all entries
    while (file >> row >> col >> value)
    {
        // Convert from 1-based to 0-based indexing if needed
        row--;
        col--;

        // Keep track of matrix dimensions
        max_row = std::max(max_row, row);
        max_col = std::max(max_col, col);

        triplets.emplace_back(row, col, value);
    }

    // Matrix dimensions are max indices + 1 (since we converted to 0-based)
    const int n = max_row + 1;

    // Check if matrix is square
    if (max_row != max_col)
    {
        throw std::runtime_error("Matrix is not square in " + filename);
    }

    // Sort triplets by row, then by column for CSR format
    std::sort(triplets.begin(), triplets.end());

    CsrMatrix<T> matrix;
    matrix.values.resize(triplets.size());
    matrix.columns.resize(triplets.size());
    matrix.row_offsets.resize(n + 1, 0);
    matrix.n = n;

    // Fill in the CSR arrays
    int current_row = -1;
    for (size_t i = 0; i < triplets.size(); i++)
    {
        int row = std::get<0>(triplets[i]);
        int col = std::get<1>(triplets[i]);
        double val = std::get<2>(triplets[i]);

        // Update row index array
        while (current_row < row)
        {
            current_row++;
            matrix.row_offsets[current_row] = i;
        }

        // Store column index and value
        matrix.columns[i] = col;
        matrix.values[i] = static_cast<T>(val);
    }

    matrix.row_offsets[n] = triplets.size();
    return matrix;
}

template <typename T>
std::vector<T> readVector(const std::string &filename)
{
    std::ifstream file(filename);
    if (!file.is_open())
    {
        throw std::runtime_error("Could not open file " + filename);
    }

    std::vector<T> values;
    double value;

    // Read all values from the file
    while (file >> value)
    {
        values.push_back(static_cast<T>(value));
    }

    // Check if we read anything
    if (values.empty())
    {
        std::cerr << "Warning: No data read from " << filename << std::endl;
    }

    file.close();
    return values;
}

template <typename T>
std::vector<T> readKnownSolution(const std::string &dvFilename, const std::string &dlFilename)
{
    std::vector<T> dvPart = readVector<T>(dvFilename);
    std::vector<T> dlPart = readVector<T>(dlFilename);

    // Negate dlPart before combining
    for (auto &val : dlPart)
    {
        val = -val;
    }

    // Create combined vector
    std::vector<T> solution;
    solution.reserve(dvPart.size() + dlPart.size());
    solution.insert(solution.end(), dvPart.begin(), dvPart.end());
    solution.insert(solution.end(), dlPart.begin(), dlPart.end());

    return solution;
}

// Error metrics
template <typename T>
UTILS_HOST T calculateRelativeError(const std::vector<T> &computed, const std::vector<T> &reference)
{
    if (computed.size() != reference.size())
    {
        std::cerr << "Error: Vector sizes don't match for error calculation" << std::endl;
        return static_cast<T>(-1.0);
    }

    T norm_diff = static_cast<T>(0.0);
    T norm_ref = static_cast<T>(0.0);

    for (size_t i = 0; i < computed.size(); i++)
    {
        T diff = computed[i] - reference[i];
        norm_diff += diff * diff;
        norm_ref += reference[i] * reference[i];
    }

    return std::sqrt(norm_diff) / std::sqrt(norm_ref);
}

template <typename T>
UTILS_HOST_DEVICE T calculateRelativeErrorRaw(const T *computed, const T *reference, int size)
{
    T norm_diff = static_cast<T>(0.0);
    T norm_ref = static_cast<T>(0.0);

    for (int i = 0; i < size; i++)
    {
        T diff = computed[i] - reference[i];
        norm_diff += diff * diff;
        norm_ref += reference[i] * reference[i];
    }

    return std::sqrt(norm_diff) / std::sqrt(norm_ref);
}

template <typename T>
UTILS_HOST T calculateBackwardError(
    const std::vector<T> &values,
    const std::vector<int> &rowIndex,
    const std::vector<int> &columns,
    const std::vector<T> &x,
    const std::vector<T> &b);

template <typename T>
UTILS_HOST T calculateBackwardError(
    const CsrMatrix<T> &matrix,
    const std::vector<T> &x,
    const std::vector<T> &b)
{
    return calculateBackwardError(matrix.values, matrix.row_offsets, matrix.columns, x, b);
}

template <typename T>
UTILS_HOST T calculateBackwardError(
    const std::vector<T> &values,
    const std::vector<int> &rowIndex,
    const std::vector<int> &columns,
    const std::vector<T> &x,
    const std::vector<T> &b)
{
    int n = b.size();
    if (rowIndex.size() != n + 1 || x.size() != static_cast<std::size_t>(n))
    {
        std::cerr << "Error: Dimensions don't match for backward error calculation" << std::endl;
        return static_cast<T>(-1.0);
    }

    // Calculate residual r = b - Ax
    std::vector<T> r = b;
    for (int i = 0; i < n; i++)
    {
        for (int j = rowIndex[i]; j < rowIndex[i + 1]; j++)
        {
            int col = columns[j];
            r[i] -= values[j] * x[col];
        }
    }

    // Calculate ||r||_2
    T r_norm = static_cast<T>(0.0);
    for (int i = 0; i < n; i++)
    {
        r_norm += r[i] * r[i];
    }
    r_norm = std::sqrt(r_norm);

    // Calculate ||A||_F (Frobenius norm)
    T A_norm = static_cast<T>(0.0);
    for (size_t i = 0; i < values.size(); i++)
    {
        A_norm += values[i] * values[i];
    }
    A_norm = std::sqrt(A_norm);

    // Calculate ||x||_2
    T x_norm = static_cast<T>(0.0);
    for (int i = 0; i < n; i++)
    {
        x_norm += x[i] * x[i];
    }
    x_norm = std::sqrt(x_norm);

    // Calculate ||b||_2
    T b_norm = static_cast<T>(0.0);
    for (int i = 0; i < n; i++)
    {
        b_norm += b[i] * b[i];
    }
    b_norm = std::sqrt(b_norm);

    // Calculate backward error: ||r||_2 / (||A||_F * ||x||_2 + ||b||_2)
    T denominator = A_norm * x_norm + b_norm;
    return r_norm / denominator;
}
