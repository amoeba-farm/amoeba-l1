#pragma once
// Worm VM v2 in Core B (Slices 1-2): the CUDA/C++ port of crate tensor-worm-vm module
// coreb, byte for byte (WVMCB001, `tensor-worm-vm dump-coreb`). See API.md.
//   common.cuh  capacities, codes, little-endian sinks, merge sort
//   wire.cuh    request kinds 19-21 (parse_part, register and control bodies)
//   bank.cuh    staging, funds, allocations, registry, manifest, subroot
//   leaf.cuh    the format B leaves of a tick's placements (leaf.rs)
//   tick.cuh    the funded tick (prepare / invoke / settle + commit); its placements rest inside its event
//   lanes.cuh   prefix sums, a stable sort and copies on a group of lanes
//   tick_lanes.cuh  the tick's prepare and settle on a group of lanes (the walk's grid), same bytes
//   carry.cuh   Slice 3: the v2 section a bank is carried in (export, install) across checkpoints and terms
#include "common.cuh"
#include "wire.cuh"
#include "bank.cuh"
#include "tick.cuh"
#include "lanes.cuh"
#include "tick_lanes.cuh"
#include "carry.cuh"
