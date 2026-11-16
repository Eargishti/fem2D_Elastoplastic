CXX = g++
CXXLIBS = -lOpenCL
# Kept -MMD -MP here, but filtered them out during the link stage below
CXXFLAGS = -std=c++17 -Wall -Wextra -MMD -MP

# ViennaCL is header-only. The custom solver remains the runtime default.
VIENNACL_INCLUDE ?= .deps/include
WITH_VIENNACL ?= $(if $(wildcard $(VIENNACL_INCLUDE)/viennacl/compressed_matrix.hpp),1,0)
VIENNACL_REVISION = dc552a8d4bba2bb028a346dc611deea0c67e3eed
SOLVER_MODE = .solver-mode-$(WITH_VIENNACL)

TARGET_PILOT = mim
TARGET_MATRIX = mat
TARGET_FEM = fem2Dquad
TARGET_VERIFICATION = verification2Dquad

OBJS_PILOT = pilotmain.o query.o matrixfunctions.o
OBJS_MATRIX = matrixmain.o query.o matrixfunctions.o
OBJS_FEM = femmain.o femhelpers.o mesh.o matrixfunctions.o query.o sparse_solver.o
OBJS_VERIFICATION = verificationmain.o femhelpers.o mesh.o matrixfunctions.o query.o sparse_solver.o
OBJS_TEST = opencl_tests.o femhelpers.o mesh.o matrixfunctions.o query.o sparse_solver.o

# Combined list of all objects for the clean rule
ALL_OBJS = $(sort $(OBJS_PILOT) $(OBJS_MATRIX) $(OBJS_FEM) $(OBJS_VERIFICATION) $(OBJS_TEST))

# Build the active entry points; matrixmain.cpp is currently an empty placeholder.
all: $(TARGET_PILOT) $(TARGET_FEM) $(TARGET_VERIFICATION)

# Build Targets (2. FIXED: Filtered out -MMD -MP flags during linking step)
$(TARGET_PILOT): $(OBJS_PILOT)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

$(TARGET_MATRIX): $(OBJS_MATRIX)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

$(TARGET_FEM): $(OBJS_FEM)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

$(TARGET_VERIFICATION): $(OBJS_VERIFICATION)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

opencl_tests: $(OBJS_TEST)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

test: opencl_tests
	RUSTICL_ENABLE=radeonsi ./opencl_tests

# Pattern rule for compilation
%.o: %.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# Changing the enabled backend invalidates only the wrapper object, not every
# FEM kernel translation unit. The stamp also handles switching back to custom.
$(SOLVER_MODE):
	rm -f .solver-mode-0 .solver-mode-1
	touch $@

sparse_solver.o: sparse_solver.cpp $(SOLVER_MODE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 -DFEM_ENABLE_VIENNACL=$(WITH_VIENNACL) $(if $(filter 1,$(WITH_VIENNACL)),-isystem $(VIENNACL_INCLUDE)) -c $< -o $@

# Use the pinned upstream snapshot: released 1.7.1 lacks the context-aware,
# zero-copy CSR constructor needed when sharing an application's OpenCL context.
fetch-viennacl: .deps/include/viennacl

# Expose only the library headers, not upstream's bundled, older CL/ headers.
.deps/include/viennacl: .deps/viennacl/viennacl/compressed_matrix.hpp
	mkdir -p .deps/include
	ln -sfn ../viennacl/viennacl $@

.deps/viennacl/viennacl/compressed_matrix.hpp:
	mkdir -p .deps
	git clone --no-checkout https://github.com/viennacl/viennacl-dev.git .deps/viennacl
	git -C .deps/viennacl checkout --detach $(VIENNACL_REVISION)

# Execution Recipes 
runpilot: $(TARGET_PILOT)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_PILOT)

# 3. FIXED: Corrected duplicate target copy-paste error
runmatrix: $(TARGET_MATRIX)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_MATRIX)

# 4. FIXED: Added correct recipe for runfem
runfem: $(TARGET_FEM)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_FEM) $(ARGS)

runverification: $(TARGET_VERIFICATION)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_VERIFICATION) $(ARGS)

# Clean Rule
.PHONY: all clean runpilot runmatrix runfem runverification test fetch-viennacl

# 5. FIXED: Added -f flag so rm doesn't crash if files are missing
clean:
	rm -f $(ALL_OBJS) $(ALL_OBJS:.o=.d) $(TARGET_PILOT) $(TARGET_MATRIX) $(TARGET_FEM) $(TARGET_VERIFICATION) opencl_tests
	rm -f .solver-mode-0 .solver-mode-1

# Include automatically generated dependency files (.d)
-include $(ALL_OBJS:.o=.d)
