#include "matrixfunctions.hpp"


int main() {
	std::cout << "========================================================\n";
	std::cout << " OpenCL CSR Matrix Diagonal Splitting Linear Solver \n";
	std::cout << "========================================================\n\n";
	// Set up a classic diagonally-dominant 4x4 matrix system for validation:
	// [ 4 -1 0 0 ] [x0] [ 3 ] Target Solution:
	// [-1 4 -1 0 ] [x1] = [ 2 ] --> [1, 1, 1, 1]
	// [ 0 -1 4 -1 ] [x2] [ 2 ]
	// [ 0 0 -1 4 ] [x3] [ 3 ]
	int num_rows = 4;
	std::vector<index_t> row_ptr = {0, 2, 5, 8, 10};
	std::vector<index_t> col_idx = {
	0, 1,
	0, 1, 2,
	1, 2, 3,
	2, 3
	};
	std::vector<scalar> values = {
	4.0f, -1.0f,
	-1.0f, 4.0f, -1.0f,
	-1.0f, 4.0f, -1.0f,
	-1.0f, 4.0f
	};
	std::vector<scalar> b = {3.0f, 2.0f, 2.0f, 3.0f};
	std::vector<scalar> x = {0.0f, 0.0f, 0.0f, 0.0f}; // Zero initial vector configuration
	index_t max_iters = 150;
	scalar tolerance = 1e-5f;
	auto start_time = std::chrono::high_resolution_clock::now();
	bool completed = solve_csr_sdd_opencl_pilot(num_rows, row_ptr, col_idx, values, b, x, max_iters, tolerance);

	auto end_time = std::chrono::high_resolution_clock::now();

	std::chrono::duration<double, std::milli> elapsed = end_time - start_time;
	if (completed) {
	std::cout << "\nCalculated System Output Vector x:\n";
	for (int i = 0; i < num_rows; ++i) {
	std::cout << " x[" << i << "] = " << x[i] << "\n";
	}
	}
	std::cout << "\nTotal Wall-Clock Function Processing Time: " << elapsed.count() << " ms\n";
	std::cout << "--------------------------------------------------------\n";
	return 0;
}
