#pragma once
// Bootstrap has a fixed descriptor. An anchor at index r+1 authenticates the
// final mixed descriptor of r. A scheduler limit is exclusive.
#ifdef __CUDACC__
#define TC_BULK_HD __host__ __device__ inline
#else
#define TC_BULK_HD inline
#endif
namespace mixed_bulk_lease {
TC_BULK_HD unsigned source_limit(unsigned ordinary, unsigned anchors) {
  const unsigned immutable = anchors>1 ? anchors-1 : 1;
  return ordinary<immutable ? ordinary : immutable;
}
TC_BULK_HD unsigned rewind_limit(unsigned greatest_prior, unsigned snapshot) {
  return greatest_prior>snapshot ? greatest_prior : snapshot;
}
}
#undef TC_BULK_HD
