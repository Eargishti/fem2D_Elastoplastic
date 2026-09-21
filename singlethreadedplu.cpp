#include <vector>
#include "matrixfunctions.hpp"



std::vector<scalar> convert_csr_to_dense_rowMajor(const CSR_Matrix& matrix) {
    index_t n = matrix.n;
    std::vector<scalar> dense(n * n, 0.0);

    for (index_t i = 0; i < n; ++i) {
        index_t row_start = matrix.row_ptr[i];
        index_t row_end = matrix.row_ptr[i + 1];
        
        for (index_t j = row_start; j < row_end; ++j) {
            index_t col = matrix.col_idx[j];
            dense[i * n + col] = matrix.values[j];
        }
    }
    return dense;
}

void solve_csr_plu(const CSR_Matrix& matrix, const std::vector<scalar>& b, std::vector<scalar>& x) {
    index_t n = matrix.n;
    if (n <= 0) return;

    std::vector<scalar> A = convert_csr_to_dense_rowMajor(matrix);

    std::vector<index_t> P(n);
    for (index_t i = 0; i < n; ++i) P[i] = i;

    for (index_t i = 0; i < n; ++i) {
        scalar max_val = 0.0;
        index_t pivot_row = i;
        for (index_t k = i; k < n; ++k) {
            scalar abs_val = std::abs(A[k * n + i]);
            if (abs_val > max_val) {
                max_val = abs_val;
                pivot_row = k;
            }
        }

        if (max_val < 1e-12) {
            throw std::runtime_error("Matrix is singular or near-singular.");
        }

        if (pivot_row != i) {
            std::swap_ranges(A.begin() + i * n, A.begin() + (i + 1) * n, A.begin() + pivot_row * n);
            std::swap(P[i], P[pivot_row]);
        }

        for (index_t j = i + 1; j < n; ++j) {
            scalar factor = A[j * n + i] / A[i * n + i];
            A[j * n + i] = factor;
            
            for (index_t k = i + 1; k < n; ++k) {
                A[j * n + k] -= factor * A[i * n + k];
            }
        }
    }

    std::vector<scalar> y(n, 0.0);
    for (index_t i = 0; i < n; ++i) {
        scalar sum = 0.0;
        for (index_t j = 0; j < i; ++j) {
            sum += A[i * n + j] * y[j];
        }
        y[i] = b[P[i]] - sum;
    }

    x.assign(n, 0.0);
    for (index_t i = n - 1; i >= 0; --i) {
        scalar sum = 0.0;
        for (index_t j = i + 1; j < n; ++j) {
            sum += A[i * n + j] * x[j];
        }
        x[i] = (y[i] - sum) / A[i * n + i];
    }
}


