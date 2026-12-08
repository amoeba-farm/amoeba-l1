// TEST ONLY: stands in for CUDA's <cooperative_groups.h> in the model build
// (tests/through_model.py). parallel/group.cuh includes that header for
// GridGroup; the model runs one block and never uses a grid.
#pragma once
namespace cooperative_groups {
struct grid_group { void sync() const { __syncthreads(); } bool is_valid() const { return true; } };
inline grid_group this_grid() { return {}; }
} // namespace cooperative_groups
