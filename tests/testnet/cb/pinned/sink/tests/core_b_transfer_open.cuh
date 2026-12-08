// Validate the registry and section before opening any traffic. The predecessor's
// signed opening binds every byte of X, including the SHA-256 of the registry.
static __device__ __noinline__ bool open_transfer(MarketState& m,const uint8_t* group,uint64_t glen,
    const uint8_t* x,uint64_t len,const uint8_t* local_chain) {
  using namespace tc::xfer;
  const uint8_t domain[32]="amoeba/xfer/group/v1";
  if (!group || glen<264 || !same(group,domain,32) || len<80 || read(x,8)!=MAGIC ||
      read(x+8,8)!=BASE) return false;
  const uint64_t n=read(x+16,8), k=read(x+24,8);
  if (!n || n>CAP || k>runtime::ROOTS || len!=80+120*n+16*k || read(x+len-16,8)!=len ||
      read(x+len-8,8)!=END || read(group+260,4)!=n || glen!=264+40*n) return false;
  uint8_t gid[32]; Sha256 h; sha_init(&h); sha_update(&h,group,glen); sha_final(&h,gid);
  if (!same(gid,x+32,32) || N!=4 || !committee.weights[0]) return false;
  unsigned active=0;
  for (unsigned v=0;v<4;++v) {
    const auto* key=group+128+32*v;
    if (committee.weights[v]!=committee.weights[0] || !crypto::ed25519::public_key_valid(key,crypto_work.ed)) return false;
    bool granted=committee.hot_purposes[v]&1;
    if (granted && !crypto::ed25519::public_key_valid(committee.hot[v],crypto_work.ed)) return false;
    active+=granted;
    for (unsigned j=0;j<v;++j)
      if (same(key,group+128+32*j,32) || (granted && (committee.hot_purposes[j]&1) &&
          same(committee.hot[v],committee.hot[j],32))) return false;
  }
  if (active<3) return false;
  uint32_t local=n, home_id=read(group+256,4);
  bool found_home=false;
  for (unsigned i=0;i<n;++i) {
    const auto* p=group+264+40*i; const auto* l=x+64+120*i;
    uint32_t id=read(p,4), roots=read(p+4,4);
    if (id==home_id) found_home=true;
    if (!roots || (i && read(p-40,4)>=id) || !same(p,l,40)) return false;
    for (unsigned j=0;j<i;++j) if (same(p+8,group+272+40*j,32)) return false;
    uint64_t out=read(l+40,8), in=read(l+48,8);
    const auto sent=wide(l+56), received=wide(l+72);
    if (sent<out || sent>((unsigned __int128)out<<62) || received<in || received>((unsigned __int128)in<<62) ||
        bool(out)!=auth::any_byte(l+88,32)) return false;
    if (id==m.market) {
      if (!same(p+8,local_chain,32) || roots!=runtime::ROOTS || out || in) return false;
      local=i;
    }
  }
  if (!found_home || local==n) return false;
  for (unsigned i=0;i<k;++i) {
    const auto* row=x+64+120*n+16*i;
    uint64_t a=read(row,8), atoms=read(row+8,8);
    if (a>=runtime::ROOTS || !atoms || (i && read(row-16,8)>=a) || (__int128)atoms>m.accounts[a].collateral)
      return false;
  }
#if TC_CREDIT
  if (k && !m.short_d) return false;  // open_carried separately verifies Final and D/R
#else
  if (k) return false;
#endif
  count=n; self=local; home=home_id;
  __builtin_memcpy(roster,group+128,128); __builtin_memcpy(custody,group+32,96);
  m.xpage=0; __builtin_memcpy(section(m),x,len); rehash(m);
  return true;
}
