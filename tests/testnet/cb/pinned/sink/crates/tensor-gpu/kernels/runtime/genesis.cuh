#pragma once
#include "../protocol/certificates.cuh"
#include "../protocol/hot_key.cuh"
#if TC_NODE_TIME
#include "../protocol/node_time.cuh"  // TimeParams (version 3)
#endif

namespace tc::runtime {
#if defined(TC_TRAFFIC_ROOTS) && TC_S5B
// Traffic harness switch: the number of
// funded accounts (Falcon roots in the genesis configuration) and session slots, set at build
// time for the single-card execution probe. Off (undefined): the measured image's 2 and 8.
constexpr uint32_t N=4, ROOTS=TC_TRAFFIC_ROOTS, SESSIONS=TC_TRAFFIC_SESSIONS, HISTORY=TC_HISTORY, BRANCHES=16, BYTES=65536;
static_assert(ROOTS >= 2 && ROOTS <= ACCOUNTS && SESSIONS >= 8, "traffic switch: 2..ACCOUNTS roots, 8+ sessions");
#elif TC_S5B
constexpr uint32_t N=4, ROOTS=2, SESSIONS=8, HISTORY=TC_HISTORY, BRANCHES=16, BYTES=65536;
#else
constexpr uint32_t N=4, ROOTS=2, SESSIONS=8, HISTORY=32, BRANCHES=16, BYTES=65536;
#endif
constexpr uint32_t WORDS=128, VERSION=1, PROFILE=1;
// Version 2 adds the per-market configuration (spec 4.2): each market's
// TENURE_POSITIONS, a u64 after the list of markets in the same order, hashed
// into the network identifier with the markets and so into the genesis id.
// Version 1 states no tenure: its version number gives every market the
// placeholder, consensus::TENURE_PLACEHOLDER (2^20), so a version-1
// configuration keeps the genesis id (and every state root) it had.
constexpr uint32_t VERSION_MARKETS=2;
#if TC_NODE_TIME
// Version 3 (docs/oracle.md): version 2's
// bytes, then the three agreed-time parameters, u64 each, after the tenures:
// time_tolerance_ms, time_transit_ms, carry_allowance_ms. They are hashed into the
// network identifier with the markets and tenures, so into the genesis id.
// Versions 1 and 2 keep their bytes and ids; under them the parameters are the
// defaults (consensus::time_params()).
constexpr uint32_t VERSION_TIME=3;
TC_FN uint64_t market_bytes(uint32_t version,uint32_t count) {
  return version==VERSION_TIME ? uint64_t(count)*12+24 : uint64_t(count)*(version==VERSION_MARKETS?12:4);
}
// A configuration's time parameters (checked by genesis_base first).
TC_FN consensus::TimeParams genesis_time(const uint8_t* bytes) {
  auto p=consensus::time_params();
  if (auth::read32(bytes+32)!=VERSION_TIME) return p;
  const uint64_t at=76+uint64_t(auth::read32(bytes+72))*12;
  p.tolerance_ms=auth::read64(bytes+at); p.transit_ms=auth::read64(bytes+at+8); p.carry_allowance_ms=auth::read64(bytes+at+16);
  return p;
}
#else
TC_FN uint64_t market_bytes(uint32_t version,uint32_t count) { return uint64_t(count)*(version==VERSION_MARKETS?12:4); }
#endif
// This is an explicit bounded allocation profile, not approved market limits.
// Market IDs/profile belong to the chain domain; queue size and launch leases
// are local resources and never enter chain identity. Given an order of
// events they change no result. They are not outside priority: a request's
// position is the order in which it reaches the leader's receive ring
// (protocol/arrival.cuh), and in the simulator queue size and leases can
// change which packet a ring takes first.
// The genesis configuration alone: what the genesis identity is computed
// from. `length` covers it and nothing after it.
// `slh`: the roots' SLH-DSA halves (ROOTS x 32 bytes: the description's SLH section, genesis below), or null: every root
// Falcon-only (docs/keys-and-identity.md).
// `deprecation`: the description's deprecation section (genesis below: a u32 set per listed market), or null: none.
// `identity`: the description's validator identity section (N x 32 bytes, each validator's SLH-DSA-SHA2-128s public key
// in committee order; docs/keys-and-identity.md), or null: none.
static __device__ __noinline__ bool genesis_base(const uint8_t* bytes,uint32_t length,uint32_t market,
    auth::Genesis<ROOTS>& roots,consensus::Committee<N>& committee,consensus::CryptoScratch& scratch,
    uint64_t* tenure=nullptr,const uint8_t* slh=nullptr,const uint8_t* deprecation=nullptr,
    const uint8_t* identity=nullptr) {
  const uint8_t domain[32]="amoeba/tensor/runtime/v1";
  if (length<76 || !auth::equal(bytes,domain,32) || auth::read32(bytes+36)!=PROFILE) return false;
  auto version=auth::read32(bytes+32);
#if TC_NODE_TIME
  if (version!=VERSION && version!=VERSION_MARKETS && version!=VERSION_TIME) return false;
#else
  if (version!=VERSION && version!=VERSION_MARKETS) return false;
#endif
  auto count=auth::read32(bytes+72);
  if (!count || uint64_t(76)+market_bytes(version,count)+ROOTS*897+N*905!=length) return false;
  bool selected=false; uint64_t chosen=consensus::TENURE_PLACEHOLDER;
  roots.deprecated=0; roots.deprecated_pad=0;
  for (uint32_t i=0;i<count;++i) {
    auto id=auth::read32(bytes+76+i*4);
    if (i && id<=auth::read32(bytes+72+i*4)) return false;
#if TC_NODE_TIME
    if (version==VERSION_MARKETS || version==VERSION_TIME) {
#else
    if (version==VERSION_MARKETS) {
#endif
      auto t=auth::read64(bytes+76+count*4+i*8);
      if (!t) return false; // a tenure of no position would hand off at every node
      if (id==market) chosen=t;
    }
    if (id==market) { selected=true; if (deprecation) roots.deprecated=auth::read32(deprecation+4*i); }
  }
  if (!selected) return false;
  if (tenure) *tenure=chosen;
  Sha256 hash; uint8_t network[32]; sha_init(&hash);
  sha_update(&hash,bytes,uint32_t(76+market_bytes(version,count))); sha_final(&hash,network);
  auto at=uint32_t(76+market_bytes(version,count));
  for (uint32_t i=0;i<ROOTS;++i) for (uint32_t j=0;j<897;++j) roots.keys[i][j]=bytes[at++];
  for (uint32_t i=0;i<ROOTS;++i) for (uint32_t j=0;j<auth::SLH_KEY_BYTES;++j) roots.slh[i][j]=slh?slh[i*auth::SLH_KEY_BYTES+j]:0;
  for (uint32_t i=0;i<N;++i) {
    for (uint32_t j=0;j<897;++j) committee.keys[i][j]=bytes[at++];
    committee.weights[i]=auth::read64(bytes+at); at+=8;
  }
  consensus::clear_hot_grants(committee);
  return consensus::configure(roots,committee,network,scratch,deprecation,deprecation?4*count:0,identity);
}
TC_FN uint64_t genesis_base_length(const uint8_t* bytes,uint32_t length) {
  if (length<76) return 0;
  return uint64_t(76)+market_bytes(auth::read32(bytes+32),auth::read32(bytes+72))+ROOTS*897+N*905;
}
// The committee description everyone loads: the genesis configuration, then
// each validator's hot-key grant (consensus::HOT_GRANT_BYTES each, in committee
// order). The grants are verified here, once, against the configuration's
// identity (which they sign), and then the genesis id is made to commit to
// them too (consensus::bind_grants, spec 2.1): the chain's genesis id is
// SHA-256 of "amoeba/tensor/genesis/v2", the configuration's identity, N and
// the grants' ids. Two descriptions that differ only in a grant are two chains.
// The description's optional sections after the grants, from the end: the validator identity section (N x 32 bytes, then
// the 8 bytes "VSLHID01"), the deprecation section (a u32 set per market
// the description lists, in its order, bit 1 << scheme id of auth::DEPRECATED_SCHEMES only, then the 8 bytes
// "DEPRECA1"; never all zero: no section is the form without any) and before it
// the SLH section (ROOTS x 32 bytes, never all zero). False for any other length or
// content. `base`: genesis_base_length.
TC_FN bool description_sections(const uint8_t* bytes,uint32_t length,uint64_t base,const uint8_t*& slh,
                                const uint8_t*& deprecation,const uint8_t*& identity) {
  slh=nullptr; deprecation=nullptr; identity=nullptr;
  const uint64_t grants=uint64_t(N)*consensus::HOT_GRANT_BYTES, pairs=uint64_t(ROOTS)*auth::SLH_KEY_BYTES;
  if (!base) return false;
  uint64_t end=length;
  // The validator identity section, last of all: N x 32 bytes then "VSLHID01" (docs/keys-and-identity.md).
  // Its keys' form (non-zero, distinct) is consensus::configure's to check.
  const uint8_t identity_mark[8]={'V','S','L','H','I','D','0','1'};
  const uint64_t identities=uint64_t(N)*consensus::IDENTITY_KEY_BYTES;
  if (end>=base+grants+identities+8 && auth::equal(bytes+end-8,identity_mark,8)) {
    end-=identities+8;
    identity=bytes+end;
  }
  const uint8_t mark[8]={'D','E','P','R','E','C','A','1'};
  if (end>=base+grants+8 && auth::equal(bytes+end-8,mark,8)) {
    const uint64_t section=4*uint64_t(auth::read32(bytes+72));
    if (end<base+grants+section+8) return false;
    end-=section+8;
    deprecation=bytes+end;
    uint32_t any=0;
    for (uint64_t i=0;i<section;i+=4) {
      const uint32_t set=auth::read32(deprecation+i);
      if (set&~auth::DEPRECATED_SCHEMES) return false;
      any|=set;
    }
    if (!any) return false;
  }
  if (end==base+grants+pairs) {
    slh=bytes+base+grants;
    uint8_t any=0; for (uint64_t i=0;i<pairs;++i) any|=slh[i];
    if (!any) return false;
  } else if (end!=base+grants) {
    return false;
  }
  return true;
}
static __device__ __noinline__ bool genesis(const uint8_t* bytes,uint32_t length,uint32_t market,
    auth::Genesis<ROOTS>& roots,consensus::Committee<N>& committee,consensus::CryptoScratch& scratch,
    consensus::HotScratch& hot,consensus::HotGrant& grant,uint64_t* tenure=nullptr) {
  auto base=genesis_base_length(bytes,length);
  // Root pairs (docs/keys-and-identity.md): when a root has an SLH-DSA half, the description ends with an SLH
  // section, ROOTS x 32 bytes after the grants (an all-zero one is refused: no section is the Falcon-only form), which
  // the configuration's identity takes after the committee (consensus::configure). Without one: as before.
  // The SLH and deprecation sections (description_sections): the configuration's identity takes them after the
  // committee (consensus::configure); a market's Genesis.deprecated is its set (docs/keys-and-identity.md).
  const uint8_t *slh, *deprecation, *identity;
  if (!description_sections(bytes,length,base,slh,deprecation,identity)) return false;
  if (!genesis_base(bytes,uint32_t(base),market,roots,committee,scratch,tenure,slh,deprecation,identity) ||
      !consensus::accept_hot_grants(committee,bytes+base,scratch,hot,grant) ||
      !consensus::bind_grants(committee)) return false;
  consensus::copy32(roots.id,committee.genesis);
  return true;
}
// Provisioning has its own signature domain; a key check cannot become a vote,
// request, grant (session or hot-key) or receipt. Never report the private bytes on either side.
static __device__ __noinline__ bool check_key(const uint8_t* key,const uint8_t* public_key,
    const uint8_t chain[32],uint32_t identity,consensus::CryptoScratch& scratch) {
  uint8_t message[68],signature[713]; const uint8_t domain[32]="amoeba/tensor/provision/v1";
  consensus::copy32(message,domain); consensus::copy32(message+32,chain); auth::write32(message+64,identity);
  auto n=crypto::falcon::sign(key,1281,message,sizeof(message),signature,sizeof(signature),scratch.sign);
  return n && crypto::falcon::verify(public_key,897,message,sizeof(message),signature,n,scratch.verify);
}
} // namespace tc::runtime
