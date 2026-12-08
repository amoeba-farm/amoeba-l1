// Included in namespace tc after MarketState. Pages contain the canonical v7 section itself.
// Bank copies carry only a page index and XH. The scalar execution owner forks into a page
// outside every live bank before a write. Checkpoints freeze their section alongside their bank.
namespace xfer {
constexpr uint32_t BASE = TC_ORACLE_CASH ? 6 : TC_CREDIT ? 5 : 4;
constexpr uint32_t CAP = MAX_TRANSFER_MARKETS;
constexpr uint64_t MAX_BYTES = 80ull + 120ull * CAP + 16ull * ACCOUNTS;
static_assert(MAX_BYTES <= UINT32_MAX, "transfer section offsets fit u32");
constexpr uint64_t MAGIC = 0x3130524546584d41ull, END = 0x3130444e45584d41ull;
constexpr uint64_t CHECKPOINT = 0x3130504b43584d41ull;
struct Page { alignas(8) uint8_t x[MAX_BYTES]; };
constexpr unsigned BANKS = TC_CB_STATE_BANKS;
__device__ Page pages[BANKS+1];
__device__ MarketState* banks[BANKS];
__device__ uint32_t count, self, home;
__device__ uint8_t roster[4][32], custody[96];
TC_FN uint64_t read(const uint8_t* p, unsigned n) {
  uint64_t v = 0; for (unsigned i=0;i<n;++i) v |= uint64_t(p[i]) << (i*8); return v;
}
TC_FN void put(uint8_t* p, uint64_t v, unsigned n) {
  for (unsigned i=0;i<n;++i) p[i]=uint8_t(v >> (i*8));
}
TC_FN unsigned __int128 wide(const uint8_t* p) {
  return read(p,8) | ((unsigned __int128)read(p+8,8)<<64);
}
TC_FN void put_wide(uint8_t* p, unsigned __int128 v) { put(p,uint64_t(v),8); put(p+8,uint64_t(v>>64),8); }
TC_FN bool same(const uint8_t* a,const uint8_t* b,unsigned n) {
  uint8_t d=0; for (unsigned i=0;i<n;++i) d|=a[i]^b[i]; return !d;
}
TC_FN uint8_t* lane(uint8_t* x,unsigned i) { return x+64+120*i; }
TC_FN uint8_t* section(const MarketState& m) { return pages[m.xpage].x; }
TC_FN uint32_t size(const uint8_t* x) { return 80+120*count+16*read(x+24,8); }
TC_FN uint32_t peer(uint8_t* x,uint32_t market) {
  for (unsigned i=0;i<count;++i) if (read(lane(x,i),4)==market) return i;
  return count;
}
TC_FN uint32_t par_at(const uint8_t* x,uint32_t a) {
  uint32_t lo=0, hi=read(x+24,8);
  const uint8_t* rows=x+64+120*count;
  while (lo<hi) { unsigned mid=lo+(hi-lo)/2; if (read(rows+16*mid,8)<a) lo=mid+1; else hi=mid; }
  return lo;
}
TC_FN uint64_t par(const uint8_t* x,uint32_t a) {
  unsigned i=par_at(x,a); const uint8_t* r=x+64+120*count+16*i;
  return i<read(x+24,8) && read(r,8)==a ? read(r+8,8) : 0;
}
TC_FN void set_par(uint8_t* x,uint32_t a,uint64_t value) {
  unsigned i=par_at(x,a), k=read(x+24,8);
  uint8_t* rows=x+64+120*count;
  if (i<k && read(rows+16*i,8)==a) {
    if (!value) { for (unsigned j=i+1;j<k;++j) __builtin_memcpy(rows+16*(j-1),rows+16*j,16); --k; }
  } else if (value) {
    for (unsigned j=k;j>i;--j) __builtin_memcpy(rows+16*j,rows+16*(j-1),16);
    ++k;
  }
  if (value) { put(rows+16*i,a,8); put(rows+16*i+8,value,8); }
  put(x+24,k,8); put(rows+16*k,size(x),8); put(rows+16*k+8,END,8);
}
TC_FN uint8_t* fork(MarketState& m) {
  for (unsigned j=0;j<=BANKS;++j) {
    bool used=j==m.xpage;
    for (unsigned b=0;b<BANKS && !used;++b) used=banks[b] && banks[b]->xpage==j;
    if (used) continue;
    const uint8_t* src=section(m);
    __builtin_memcpy(pages[j].x,src,size(src)); m.xpage=j; return pages[j].x;
  }
  return nullptr;
}
TC_FN void hash(const MarketState& m, uint8_t out[32]) {
  const char domain[32]="amoeba/xfer/state/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,section(m),size(section(m))); sha_final(&h,out);
}
TC_FN void rehash(MarketState& m) { hash(m,m.xh); }
TC_FN bool valid_hash(const MarketState& m) {
  if (m.xpage>BANKS || read(section(m)+24,8)>ACCOUNTS) return false;
  uint8_t digest[32]; hash(m,digest); return same(m.xh,digest,32);
}
// The fact (FACT_BYTES = 184): ... then the open tag at 176 (the shared-USDC spec, section 10; 0: none).
constexpr uint32_t FACT_BYTES = 184;
// The least an opening transfer (an OUT with an open tag) moves: 1 USDC. Binding a slot
// then ties up at least this much a slot (the shared-USDC spec, section 10, "Known limits").
constexpr uint64_t OPEN_TRANSFER_MIN = 1000000;
TC_FN void fact(uint8_t* f,uint8_t* x,unsigned d,uint32_t a,uint32_t da,uint64_t seq,uint64_t amount,
                unsigned __int128 after,const uint8_t* id,uint64_t open_tag) {
  const char domain[32]="amoeba/xfer/fact/v1";
  __builtin_memcpy(f,domain,32); __builtin_memcpy(f+32,lane(x,self)+8,32); __builtin_memcpy(f+64,lane(x,d)+8,32);
  __builtin_memcpy(f+96,lane(x,self),4); __builtin_memcpy(f+100,lane(x,d),4);
  put(f+104,a,4); put(f+108,da,4); put(f+112,seq,8); put(f+120,amount,8); put_wide(f+128,after);
  __builtin_memcpy(f+144,id,32); put(f+176,open_tag,8);
}
TC_FN void advance_out(MarketState& m,unsigned d,const TxVector& tx,const uint8_t* id) {
  m.last_out=m.executed;
  uint8_t* x=section(m); uint8_t* l=lane(x,d);
  uint64_t amount=tx.reserved[0], seq=read(l+40,8)+1;
  auto after=wide(l+56)+amount; put(l+40,seq,8); put_wide(l+56,after);
  uint8_t f[FACT_BYTES]; fact(f,x,d,tx.account,uint32_t(tx.target>>32),seq,amount,after,id,tx.reserved[1]);
  const char domain[32]="amoeba/xfer/link/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,l+88,32); sha_update(&h,f,FACT_BYTES); sha_final(&h,l+88);
}
}
