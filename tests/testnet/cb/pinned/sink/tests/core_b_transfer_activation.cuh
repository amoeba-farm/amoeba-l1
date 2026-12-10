// The legacy predecessor hashes only zero lanes at activation. These bytes
// enter the successor opening; the executing predecessor keeps its base roots.
// A transfer build (TC_MARKET_TRANSFER) instead upgrades its registry at a term end (`upgrade`, below).
namespace activation {
struct Input {
  const uint8_t* group;
  uint64_t size;
  const uint8_t* proofs;  // ordered 168-byte original CASH preimages + 192-byte signed withdraw facts
  uint64_t bytes;
};
#if !TC_MARKET_TRANSFER
__device__ uint64_t sent[runtime::ROOTS];
constexpr uint64_t UNSEEN=~0ull;   // a pinned slot (below) with no withdraw fact on this chain yet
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
  // Where each row's withdraw facts on this chain start. A slot with a carried bridge recipient (the opening's
  // bridge_recipients: a re-anchor pins one for every keyed slot that moved money over the bridge on an earlier chain;
  // a ROOT_CHANGE pins one too) may hold `sent` from before this chain, whose facts name an older chain id and an
  // older bridge key: its baseline is the total its first fact here starts from, or its whole `sent` with no fact
  // here (the re-anchored opening carried it; nothing on this chain can sign for it). Every other slot starts at zero.
  for (unsigned i=0;i<runtime::ROOTS;++i) sent[i]=auth::any_byte(carried_bridge_recipients[i],32) ? UNSEEN : 0;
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
    if (amount && after>=amount && sent[request.account]==UNSEEN) sent[request.account]=after-amount;
    if (!amount || pos<=last || pos>s.market.executed || after<amount || after-amount!=sent[request.account] ||
        !auth::equal(f,wd,32) || !auth::equal(f+32,chain,32) || auth::read32(f+64)!=s.market.market ||
        auth::read32(f+68)!=request.account || !auth::equal(f+72,id,32) || auth::read64(f+104)!=amount ||
        !crypto::ed25519::verify_valid_key(g+128+32*local.role,32,f,128,f+128,64,crypto_work.ed)) return false;
    sent[request.account]=after; last=pos;
  }
  for (unsigned i=0;i<runtime::ROOTS;++i) if (sent[i]!=UNSEEN && sent[i]!=s.market.accounts[i].sent) return false;
  Sha256 h; uint8_t gid[32], zeros[80]={};
  sha_init(&h); sha_update(&h,g,in.size); sha_final(&h,gid);
  sha_update(&opening,"AMXFER01",8); hash_u64(opening,TC_ORACLE_CASH?6:TC_CREDIT?5:4);
  hash_u64(opening,n); hash_u64(opening,0); sha_update(&opening,gid,32);
  for (unsigned i=0;i<n;++i) { sha_update(&opening,g+264+40ull*i,40); sha_update(&opening,zeros,80); }
  hash_u64(opening,80+120ull*n); sha_update(&opening,"AMXEND01",8);
  return true;
}
#else
// The registry upgrade at an activated (v7) chain's term end (docs/markets.md;
// the shared-USDC spec, section 2: "more markets require provisioning sufficient capacity and an authenticated
// registry upgrade"). `in.group` is the approved successor registry G'; there is no evidence (the v7 state already
// carries typed CASH records, which activation's withdraw facts stand in for). G' must keep the running registry G
// (rebuilt here from the section: the custody domain, roster and home it was opened with, then its N entries, so
// H(G) equals the section's group id) byte for byte: the same Solana cluster, program, mint, persistent bridge keys
// and home, and every peer of G as the first N entries of G' at the same market id, roots and permanent chain id
// (so an id's chain or custody cannot be replaced and the dense indices stay). It only adds peers, sorted above
// every old id, each with positive roots and a chain id no other entry has, N' <= MAX_TRANSFER_MARKETS. The
// successor opening's section is this one with G': the base format, the old lanes (sequences, totals, tips) and
// par rows exactly, a zero lane for each new peer, the group id H(G'), the new length and footer: the layout
// activation hashes. A new peer activates on G' from its own base-format predecessor (`append`).
template<typename St>
static __device__ __noinline__ bool upgrade(Sha256& opening,const St& s,const uint8_t*,const Input& in) {
  const uint8_t domain[32]="amoeba/xfer/group/v1";
  const auto* g=in.group;
  const auto& m=s.market;
  if (!g || in.size<264 || in.size>UINT32_MAX || !auth::equal(g,domain,32) || in.bytes || in.proofs ||
      !xfer::valid_hash(m)) return false;
  uint8_t* x=xfer::section(m);
  const uint32_t old=xfer::count, n=auth::read32(g+260);
  const uint64_t k=xfer::read(x+24,8);
  if (n<old || n>xfer::CAP || in.size!=264+40ull*n || xfer::read(x+16,8)!=old || k>runtime::ROOTS ||
      !auth::equal(g+32,xfer::custody,96) || !auth::equal(g+128,xfer::roster[0],128) || auth::read32(g+256)!=xfer::home)
    return false;
  // H(G) over the running registry: the same 260-byte head, the old count and the old entries (the lanes' first 40).
  Sha256 h; uint8_t gid[32], count_le[4];
  auth::write32(count_le,old);
  sha_init(&h); sha_update(&h,g,260); sha_update(&h,count_le,4);
  for (unsigned i=0;i<old;++i) sha_update(&h,xfer::lane(x,i),40);
  sha_final(&h,gid);
  if (!auth::equal(gid,x+32,32)) return false;
  for (unsigned i=0;i<n;++i) {
    const auto* peer=g+264+40ull*i;
    if (i<old) { if (!auth::equal(peer,xfer::lane(x,i),40)) return false; continue; }
    if (!auth::read32(peer+4) || auth::read32(peer-40)>=auth::read32(peer)) return false;
    for (unsigned j=0;j<i;++j) if (auth::equal(peer+8,g+272+40ull*j,32)) return false;
  }
  sha_init(&h); sha_update(&h,g,in.size); sha_final(&h,gid);
  const uint8_t zeros[80]={};
  sha_update(&opening,"AMXFER01",8); hash_u64(opening,xfer::read(x+8,8));
  hash_u64(opening,n); hash_u64(opening,k); sha_update(&opening,gid,32);
  for (unsigned i=0;i<n;++i) {
    sha_update(&opening,g+264+40ull*i,40);
    sha_update(&opening,i<old ? xfer::lane(x,i)+40 : zeros,80);
  }
  sha_update(&opening,x+64+120ull*old,uint32_t(16*k));
  hash_u64(opening,80+120ull*n+16*k); sha_update(&opening,"AMXEND01",8);
  return true;
}
#endif
}
