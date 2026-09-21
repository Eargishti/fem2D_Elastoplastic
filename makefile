CXX = g++
CXXLIBS = -lOpenCL
# Kept -MMD -MP here, but filtered them out during the link stage below
CXXFLAGS = -Wall -Wextra -MMD -MP

TARGET_PILOT = mim
TARGET_MATRIX = mat
TARGET_FEM = fem2Dquad

OBJS_PILOT = pilotmain.o query.o matrixfunctions.o
OBJS_MATRIX = matrixmain.o query.o matrixfunctions.o
OBJS_FEM = femmain.o femhelpers.o mesh.o matrixfunctions.o query.o

# Combined list of all objects for the clean rule
ALL_OBJS = $(sort $(OBJS_PILOT) $(OBJS_MATRIX) $(OBJS_FEM))

# 1. FIXED: Moved 'all' to the top so running 'make' builds everything by default
all: $(TARGET_PILOT) $(TARGET_MATRIX) $(TARGET_FEM)

# Build Targets (2. FIXED: Filtered out -MMD -MP flags during linking step)
$(TARGET_PILOT): $(OBJS_PILOT)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

$(TARGET_MATRIX): $(OBJS_MATRIX)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

$(TARGET_FEM): $(OBJS_FEM)
	$(CXX) $(filter-out -MMD -MP,$(CXXFLAGS)) -o $@ $^ $(CXXLIBS)

# Pattern rule for compilation
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Execution Recipes 
runpilot: $(TARGET_PILOT)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_PILOT)

# 3. FIXED: Corrected duplicate target copy-paste error
runmatrix: $(TARGET_MATRIX)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_MATRIX)

# 4. FIXED: Added correct recipe for runfem
runfem: $(TARGET_FEM)
	RUSTICL_ENABLE=radeonsi ./$(TARGET_FEM)

# Clean Rule
.PHONY: all clean runpilot runmatrix runfem

# 5. FIXED: Added -f flag so rm doesn't crash if files are missing
clean:
	rm -f $(ALL_OBJS) $(ALL_OBJS:.o=.d) $(TARGET_PILOT) $(TARGET_MATRIX) $(TARGET_FEM)

# Include automatically generated dependency files (.d)
-include $(ALL_OBJS:.o=.d)
