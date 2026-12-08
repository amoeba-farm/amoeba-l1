// The legacy predecessor hashes only zero lanes at activation. These bytes
// enter the successor opening; the executing predecessor keeps its base roots.
namespace activation {
struct Input {
  const uint8_t* group;
  uint64_t size;
  const uint8_t* proofs;  // ordered 168-byte original CASH preimages + 192-byte signed withdraw facts
  uint64_t bytes;
};
__device__ uint64_t sent[runtime::ROOTS];
__device__ auth::Parsed request;

template<typename St>
static __device__ __noinline__ bool append(Sha256& opening,const St& s,const uint8_t* chain,const Input& in) {
  const uint8_t domain[32]="amoeba/xfer/group/v1";
  const auto* g=in.group;
  if (!g || in.size<264 || in.size>UINT32_MAX || !auth::equal(g,domain,32) || in.bytes%360 || (in.bytes && !in.proofs) ||
      local.role>=4 || N!=4 || !committee.weights[0] || s.market.test_faucet) return false;
  uint32_t n=auth::read32(g+260), home=auth::read32(g+256);
  if (!n || in.size!=264+40ull*n) return false;
  bool local_peer=false, home_peer=false;
  for (unsigned v=0;v<4;++v) {
    const auto* key=g+128+32*v;
    if (committee.weights[v]!=committee.weights[0] || !crypto::ed25519::public_key_valid(key,crypto_work.ed)) return false;
    for (unsigned j=0;j<v;++j) if (auth::equal(key,g+128+32*j,32)) return false;
  }
  for (unsigned i=0;i<n;++i) {
    const auto* peer=g+264+40ull*i;
    uint32_t market=auth::read32(peer), roots=auth::read32(peer+4);
    if (!roots || (i && auth::read32(peer-40)>=market)) return false;
    for (unsigned j=0;j<i;++j) if (auth::equal(peer+8,g+272+40ull*j,32)) return false;
    home_peer |= market==home;
    if (market==s.market.market) {
      if (roots!=runtime::ROOTS || !auth::equal(peer+8,chain,32)) return false;
      local_peer=true;
    }
  }
  if (!local_peer || !home_peer) return false;
  for (unsigned i=0;i<runtime::ROOTS;++i) sent[i]=0;
  const uint8_t wd[32]="amoeba/bridge/withdraw-fact/v1", rid_domain[32]="amoeba/tensor/request/v1";
  uint64_t last=0;
  for (uint64_t at=0;at<in.bytes;at+=360) {
    const uint8_t* original=in.proofs+at; const uint8_t* f=original+168;
    uint8_t frame[172]={}, id[32];
    __builtin_memcpy(frame,original,168); frame[168]=2;
    if (!auth::parse(frame,sizeof(frame),request) || request.kind!=auth::CASH || request.trade.op!=OP_WITHDRAW ||
        request.account>=runtime::ROOTS || request.market!=s.market.market || !auth::equal(original+32,chain,32)) return false;
    Sha256 h; sha_init(&h); sha_update(&h,rid_domain,32); sha_update(&h,original,168); sha_final(&h,id);
    uint64_t amount=request.trade.reserved[0], after=auth::read64(f+112), pos=auth::read64(f+120);
    if (!amount || pos<=last || pos>s.market.executed || after<amount || after-amount!=sent[request.account] ||
        !auth::equal(f,wd,32) || !auth::equal(f+32,chain,32) || auth::read32(f+64)!=s.market.market ||
        auth::read32(f+68)!=request.account || !auth::equal(f+72,id,32) || auth::read64(f+104)!=amount ||
        !crypto::ed25519::verify_valid_key(g+128+32*local.role,32,f,128,f+128,64,crypto_work.ed)) return false;
    sent[request.account]=after; last=pos;
  }
  for (unsigned i=0;i<runtime::ROOTS;++i) if (sent[i]!=s.market.accounts[i].sent) return false;
  Sha256 h; uint8_t gid[32], zeros[80]={};
  sha_init(&h); sha_update(&h,g,in.size); sha_final(&h,gid);
  sha_update(&opening,"AMXFER01",8); hash_u64(opening,TC_ORACLE_CASH?6:TC_CREDIT?5:4);
  hash_u64(opening,n); hash_u64(opening,0); sha_update(&opening,gid,32);
  for (unsigned i=0;i<n;++i) { sha_update(&opening,g+264+40ull*i,40); sha_update(&opening,zeros,80); }
  hash_u64(opening,80+120ull*n); sha_update(&opening,"AMXEND01",8);
  return true;
}
}
