// AMMCMP01 is a little-endian, 16-byte aligned snapshot of a quiescent market.
// No pointer or derived tree is part of the wire representation. Offsets and
// lengths include zero padding. Indexed records are sorted by logical index.
#pragma once
#include <string.h>
#include "auth.cuh"

namespace tc::market_compress {
using namespace tc::auth;
struct Single {
  TC_FN unsigned rank() const { return 0; }
  TC_FN unsigned size() const { return 1; }
  TC_FN void sync() const {}
};
struct Runtime {
  uint8_t genesis_id[32], chain_id[32], stream_root[32];
  uint64_t term, position;
  uint8_t applied_id[32];
  uint64_t executed_position, queued_position;
  uint32_t rows, stream_root_known, lazy_promoted_through, pad;
  merkle::Transcript rolling_tree;
  uint64_t rolling_applied;
  uint8_t rolling_anchor[32];
};
enum Section { Balances, Orders, Roots, Sessions, Receipts, Pending, Backups, FreeRuns,
#if TC_RANGES
               Extensions, WormSlots, Ranges, Opened, Changed, Falcon, Recipients, Sections };
#else
               Extensions, WormSlots, Opened, Changed, Falcon, Recipients, Sections };
#endif
template<class T> struct Indexed { uint32_t index, pad; T row; };
#if TC_RANGES
struct BookRow { uint32_t slot; uint16_t price; uint8_t side, pad; Order row; uint32_t range; };
#else
struct BookRow { uint32_t slot; uint16_t price; uint8_t side, pad; Order row; };
#endif
struct Run { uint32_t first, length; };
struct Recipient { uint32_t account; uint8_t bytes[32]; };
struct Directory { uint64_t offset; uint32_t count, stride; };
constexpr uint32_t FEATURES = TC_COLLATERAL | TC_CREDIT << 1 | TC_ORACLE_CASH << 2 |
    TC_SETTLEMENT << 3 | TC_MAKER_SLOTS << 4 | TC_NODE_TIME << 5 | TC_FORMAT_B << 6
#if TC_WORM_GUARD
    | 128
#endif
#if TC_AUTH_MERKLE_AUTHORITY
    | 256
#endif
#if TC_CB_LAZY_KEY_TABLES
    | 512
#endif
#if TC_CHUNKED_LEVELS
    | 1024
#endif
#if TC_LIST_STREAM
    | 4096
#endif
#if TC_SPOT
    | 8192   // the spot rows and header (a spot image never loads into a futures build, nor the reverse)
#endif
#if TC_RANGES
    | 65536
#endif
#if TC_RELIST
    | 16384
#endif
#if TC_UNIFIED
    | 32768  // the unified engine: no image of its state is written or taken (below)
#endif
    ;
struct alignas(16) Header {
  char magic[8];
  uint32_t version, flags, market_id, roots_cap, sessions_cap, receipts_cap;
  uint32_t accounts_cap, orders_cap, ticks, header_bytes;
  uint64_t total_bytes;
  uint8_t digest[32], history[32], opened_root[32];
  uint64_t executed;
  uint32_t free_head, live, best_bid, best_ask, session_count, receipt_count, deprecated, keys_only;
#if TC_SPOT
  // The spot market (TC_SPOT): both totals, the grid and the term's roll input (tc/types.cuh MarketState).
  uint64_t total_base, total_quote, grid_lo, grid_step, grid_lot, roll_lots[2], roll_ticks[2];
  uint32_t test_faucet;
#elif TC_COLLATERAL
  uint64_t total_collateral;
  uint32_t test_faucet;
#endif
#if TC_CREDIT
  uint32_t credit_owner;
  uint64_t credit_limit, short_d, short_r;
#endif
#if TC_ORACLE_CASH
  uint64_t oracle_in, oracle_out;
#endif
#if TC_SETTLEMENT
  settle::Chain settle;
  uint32_t ring_mode;
#endif
#if TC_MAKER_SLOTS
  uint32_t slot_capacity;
#endif
#if TC_NODE_TIME
  uint64_t node_time;
#endif
#if TC_RANGES
  RangeTerms rterms;
  int64_t pool_base;
  uint64_t exposure;
#endif
  merkle::Transcript transcript;
  auth::PoolCounts pools;   // the term's key pool counts (auth.cuh PoolCounts), copied as the state's
  Runtime runtime;
  Directory sections[Sections];
  uint8_t sha256_body[32];
  alignas(16) uint8_t sha256_header[32];
};
static_assert(offsetof(Header, sha256_header) + 32 == sizeof(Header));
#if TC_UNIFIED
#elif TC_SPOT
static_assert(sizeof(Indexed<Balance>) == 56);   // the 48-byte spot row
#elif TC_COLLATERAL
static_assert(sizeof(Indexed<Balance>) == 40);
#endif
// Extensions preserve the optional execution engines, including their uncommitted
// in-flight fields. These have their own ABI, guarded by flags and the stride.
struct Extension {
#if TC_WORM_GUARD
  uint8_t senders[worm::SENDERS][32], digest[32];
  worm::Mark mark;
#endif
#if TC_MAKER_SLOTS
  slots::SlotBank bank;
#endif
};
struct Keys { uint8_t (*recipients)[32]; };
constexpr unsigned SHARDS = 64;
struct Work {
  Header h;
  uint32_t prefix[Sections][SHARDS], seen[(ORDERS+31)/32], ok;
#if TC_RANGES
  uint32_t held_head[ACCOUNTS], held_next[ORDERS];
  int64_t slope_changes[TICKS];
#endif
};
TC_FN uint64_t aligned(uint64_t n) { return (n+15) & ~uint64_t(15); }
TC_FN bool aligned_ptr(const void* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 15); }
template<class T> TC_FN bool populated(const T& v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  for (unsigned i=0;i<sizeof(T);++i) if (p[i]) return true;
  return false;
}
TC_FN void hash(const void* data, uint64_t n, uint8_t digest[32]) {
  Sha256 h; sha_init(&h);
  auto* bytes = static_cast<const uint8_t*>(data);
  while (n) {
    uint32_t part = n > UINT32_MAX ? UINT32_MAX : uint32_t(n);
    sha_update(&h, bytes, part); bytes += part; n -= part;
  }
  sha_final(&h,digest);
}
template<class T> TC_FN T* section(void* base, const Header& h, Section id) {
  return reinterpret_cast<T*>(static_cast<uint8_t*>(base)+h.sections[id].offset);
}
template<class T> TC_FN const T* section(const void* base, const Header& h, Section id) {
  return reinterpret_cast<const T*>(static_cast<const uint8_t*>(base)+h.sections[id].offset);
}
template<class T, class Group> TC_FN void clear(T& v, Group g) {
  auto* p = reinterpret_cast<uint8_t*>(&v);
  for (size_t i=g.rank();i<sizeof(T)/4;i+=g.size()) reinterpret_cast<uint32_t*>(p)[i]=0;
  if (!g.rank()) for (size_t i=sizeof(T)/4*4;i<sizeof(T);++i) p[i]=0;
}
// Each shard counts and writes its own consecutive range. Prefixes determine
// the unique wire order independent of grid dimensions and GPU scheduling.
template<class T, class Visit, class Group>
TC_FN void compact(Work& w, Section id, uint32_t limit, void* dst, Visit visit, Group g) {
  for (unsigned shard=g.rank();shard<SHARDS;shard+=g.size()) {
    uint32_t n=0;
    T* rows = dst ? section<T>(dst,w.h,id)+w.prefix[id][shard] : nullptr;
    auto emit = [&](const T& row) { if (rows) rows[n]=row; ++n; };
    uint32_t end=uint64_t(limit)*(shard+1)/SHARDS;
    for (uint32_t i=uint64_t(limit)*shard/SHARDS;i<end;++i) visit(i,emit);
    if (!dst) w.prefix[id][shard]=n;
  }
  if (!dst && !g.rank()) w.h.sections[id].stride=sizeof(T);
}
template<class T, class Group, class Present>
TC_FN void indexed(Work& w,Section id,const T* rows,uint32_t n,void* dst,Present present,Group g) {
  compact<Indexed<T>>(w,id,n,dst,[&](uint32_t i,auto emit) {
    if (present(rows[i])) emit(Indexed<T>{i,0,rows[i]});
  },g);
}
#if !TC_UNIFIED
// (TC_UNIFIED: an AMMCMP01 image holds one market's MarketState; the unified engine is every market of the chain in
// one state, so no image of it is written or taken: the pager's dehydrate, hydrate and page refuse it, and the one
// engine stays resident in its hot slot. Its checkpoints and term carry are contract 14's.)
template<uint32_t R,uint32_t S,uint32_t H,class Group>
TC_FN void visit(const State<R,S,H>& s, Keys keys, Work& w, void* dst, bool only, const Header* saved, Group g) {
  auto nonzero=[](const auto& v){return populated(v);};
#if TC_RANGES
  compact<Indexed<RangeClaim>>(w,Ranges,only?0:ACCOUNTS*RG_MAX_CLAIMS,dst,[&](uint32_t i,auto emit){
    const auto& claim=s.market.claims[i/RG_MAX_CLAIMS][i%RG_MAX_CLAIMS];
    if (claim.range || claim.lots) emit(Indexed<RangeClaim>{i,0,claim});
  },g);
#endif
  indexed(w,Balances,s.market.accounts,only?0:ACCOUNTS,dst,nonzero,g);
  compact<BookRow>(w,Orders,only?0:2*TICKS,dst,[&](uint32_t i,auto emit){
    uint32_t side=i/TICKS, price=i%TICKS;
    for (uint32_t at=s.market.levels[side][price].head;at!=NIL;at=s.market.orders[at].next)
#if TC_RANGES
      emit(BookRow{at,uint16_t(price),uint8_t(side),0,s.market.orders[at],s.market.order_range[at]});
#else
      emit(BookRow{at,uint16_t(price),uint8_t(side),0,s.market.orders[at]});
#endif
  },g);
  indexed(w,Roots,s.roots,only?0:R,dst,nonzero,g);
  indexed(w,Sessions,s.sessions,only?0:s.session_count,dst,nonzero,g);
  indexed(w,Receipts,s.receipts,only?0:s.receipt_count,dst,[](const Receipt& r){
    return r.result.position || populated(r.request);
  },g);
  indexed(w,Pending,s.pending,only?0:PENDING_KEYS,dst,[](const PendingKey& p){return p.have!=0;},g);
  indexed(w,Backups,s.backup,only?0:BACKUP_CONTEXTS,dst,[](const BackupContext& b){return b.at!=0;},g);
  compact<Run>(w,FreeRuns,only?0:1,dst,[&](uint32_t,auto emit) {
    uint32_t at=s.market.free_head;
    while (at!=NIL) {
      uint32_t first=at;
      while (s.market.orders[at].next==at+1) ++at;
      emit(Run{first,at-first+1});
      at=s.market.orders[at].next;
    }
  },g);
  if (!g.rank()) {
    if (!dst) w.h.sections[Extensions].stride=sizeof(Extension);
#if TC_WORM_GUARD || TC_MAKER_SLOTS
    if (!only && dst) {
      auto* e=section<Extension>(dst,w.h,Extensions);
#if TC_WORM_GUARD
      for (unsigned i=0;i<worm::SENDERS;++i) merkle::copy32(e->senders[i],s.worm.senders[i]);
      e->mark=s.worm.mark; merkle::copy32(e->digest,s.worm.digest);
#endif
#if TC_MAKER_SLOTS
      e->bank=s.bank;
#endif
    }
#endif
  }
#if TC_WORM_GUARD
  indexed(w,WormSlots,s.worm.slots,only?0:worm::SLOTS,dst,[](const worm::Slot& slot){
    return slot.owner!=worm::NO_OWNER;
  },g);
#else
  if (!dst) {
    if (!g.rank()) w.h.sections[WormSlots].stride=1;
    for(unsigned j=g.rank();j<SHARDS;j+=g.size()) w.prefix[WormSlots][j]=0;
  }
#endif
  if (saved) return;
  compact<OpenedKey>(w,Opened,R,dst,[&](uint32_t i,auto emit){
    if (auto* p=opened_key_ptr(i)) emit(*p);
  },g);
  compact<ChangedKey>(w,Changed,2*(R<ROOT_CHANGE_SLOTS?R:ROOT_CHANGE_SLOTS),dst,[&](uint32_t i,auto emit){
    if (auto* p=changed_key_ptr(i/2,i%2)) emit(*p);
  },g);
  compact<FalconKey>(w,Falcon,2*(S<FALCON_SLOTS?S:FALCON_SLOTS),dst,[&](uint32_t i,auto emit){
    if (auto* p=falcon_key_ptr(i/2,i%2)) emit(*p);
  },g);
  compact<Recipient>(w,Recipients,R,dst,[&](uint32_t i,auto emit){
    if (populated(keys.recipients[i])) { Recipient r{i,{}}; merkle::copy32(r.bytes,keys.recipients[i]); emit(r); }
  },g);
}
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN void scalars(Header& h,const State<R,S,H>& s,const Runtime& rt) {
  const auto& m=s.market;
  const char magic[]="AMMCMP01";
  for(unsigned i=0;i<8;++i) h.magic[i]=magic[i];
  h.version=1; h.header_bytes=sizeof(h); h.flags=FEATURES; h.market_id=m.market;
  h.roots_cap=R; h.sessions_cap=S; h.receipts_cap=H; h.accounts_cap=ACCOUNTS;
  h.orders_cap=ORDERS; h.ticks=TICKS;
  h.runtime=rt; h.transcript=s.transcript;
  merkle::copy32(h.digest,m.digest); merkle::copy32(h.history,s.history);
  merkle::copy32(h.opened_root,s.opened_root);
#if TC_RANGES
  h.rterms=m.rterms; h.pool_base=m.pool_pay_at_0; h.exposure=rg_pool_max_e(&m);
#endif
  h.executed=m.executed; h.free_head=m.free_head; h.live=m.live; h.best_bid=m.best_bid; h.best_ask=m.best_ask;
  h.session_count=s.session_count; h.receipt_count=s.receipt_count; h.deprecated=s.deprecated; h.pools=s.pools;
#if TC_SPOT
  h.total_base=m.total_base; h.total_quote=m.total_quote; h.grid_lo=m.grid_lo; h.grid_step=m.grid_step;
  h.grid_lot=m.grid_lot; h.test_faucet=m.test_faucet;
  for(int i=0;i<2;++i){h.roll_lots[i]=m.roll_lots[i];h.roll_ticks[i]=m.roll_ticks[i];}
#elif TC_COLLATERAL
  h.total_collateral=m.total_collateral; h.test_faucet=m.test_faucet;
#endif
#if TC_CREDIT
  h.credit_owner=m.credit_owner; h.credit_limit=m.credit_limit; h.short_d=m.short_d; h.short_r=m.short_r;
#endif
#if TC_ORACLE_CASH
  h.oracle_in=m.oracle_in; h.oracle_out=m.oracle_out;
#endif
#if TC_SETTLEMENT
  h.settle=s.settle; h.ring_mode=s.ring_mode;
#endif
#if TC_MAKER_SLOTS
  h.slot_capacity=s.slot_capacity;
#endif
#if TC_NODE_TIME
  h.node_time=s.node_time;
#endif
}
template<uint32_t R,uint32_t S,uint32_t H,class Group>
TC_FN uint64_t compressed_size(const State<R,S,H>& s,Keys keys,const Runtime& rt,Work& w,Group g,bool only=false,const Header* saved=nullptr) {
  clear(w.h,g); g.sync();
  if (!g.rank()) { scalars(w.h,s,rt); w.h.keys_only=only; }
  g.sync();
  if (!g.rank()) w.ok=s.session_count<=S && s.receipt_count<=H && (only || valid_book_structure(s.market));
  g.sync();
  if (!w.ok) return 0;
  visit(s,keys,w,nullptr,only,saved,g);
  g.sync();
  if (!g.rank()) {
    uint64_t bytes=sizeof(Header);
    for(unsigned k=0;k<Sections;++k) {
      unsigned i=(Opened+k)%Sections;
      if (saved && i>=Opened) {
        const auto& keys_section=saved->sections[i];
        w.h.sections[i]=keys_section;
        bytes+=aligned(uint64_t(keys_section.count)*keys_section.stride);
        continue;
      }
      auto& d=w.h.sections[i]; d.offset=bytes; d.count=0;
      for(unsigned j=0;j<SHARDS;++j) {
        uint32_t n=(i==Extensions) ? 0 : w.prefix[i][j]; w.prefix[i][j]=d.count; d.count+=n;
      }
#if TC_WORM_GUARD || TC_MAKER_SLOTS
      if (i==Extensions) d.count=!only;
#endif
      bytes+=aligned(uint64_t(d.count)*d.stride);
    }
    w.h.total_bytes=bytes;
    if (!saved && (w.h.sections[Opened].count!=opened_key_count || w.h.sections[Changed].count!=changed_key_count ||
        w.h.sections[Falcon].count!=falcon_key_count)) w.h.total_bytes=0;
  }
  g.sync(); return w.h.total_bytes;
}
template<uint32_t R,uint32_t S,uint32_t H,class Group>
TC_FN bool dehydrate(const State<R,S,H>& s,Keys keys,const Runtime& rt,void* dst,uint64_t cap,
                     uint64_t* written,Work& w,Group g,bool only=false,const Header* saved=nullptr) {
  uint64_t n=compressed_size(s,keys,rt,w,g,only,saved);
  if (!g.rank()) *written=n;
  if (!n || cap<n || !aligned_ptr(dst)) return false;
  // Zero wire padding even when reusing a dirty allocation. An inactive
  // resident already owns the canonical key sections at the start of dst.
  uint64_t first=saved?w.h.sections[Balances].offset:sizeof(Header);
  for(uint64_t i=first/4+g.rank();i<n/4;i+=g.size()) static_cast<uint32_t*>(dst)[i]=0;
  g.sync();
  visit(s,keys,w,dst,only,saved,g);
  g.sync();
  if (!g.rank()) {
    hash(static_cast<uint8_t*>(dst)+sizeof(Header),n-sizeof(Header),w.h.sha256_body);
    hash(&w.h,offsetof(Header,sha256_header),w.h.sha256_header);
    memcpy(dst,&w.h,sizeof(w.h));
  }
  g.sync(); return true;
}
template<class T,class Index>
TC_FN bool sorted(const void* src,const Header& h,Section id,uint32_t limit,Index index) {
  const auto* rows=section<T>(src,h,id);
  for(uint32_t i=0;i<h.sections[id].count;++i)
    if (index(rows[i])>=limit || (i && index(rows[i-1])>=index(rows[i]))) return false;
  return true;
}
// Check the complete directory, topology and both digests before touching a
// destination, including on an import into the only remaining hot slot.
template<uint32_t R,uint32_t S,uint32_t H>
TC_FN bool validate(const void* src,uint64_t len,Work& w,bool allow_keys=false) {
  if (!aligned_ptr(src) || len<sizeof(Header)) return false;
  const auto& h=*static_cast<const Header*>(src);
  const char magic[]="AMMCMP01";
  for(unsigned i=0;i<8;++i) if(h.magic[i]!=magic[i]) return false;
  if (h.version!=1 || h.flags!=FEATURES || h.header_bytes!=sizeof(Header) || h.total_bytes!=len ||
      h.roots_cap!=R || h.sessions_cap!=S || h.receipts_cap!=H || h.accounts_cap!=ACCOUNTS ||
      h.orders_cap!=ORDERS || h.ticks!=TICKS || h.session_count>S || h.receipt_count>H ||
      h.keys_only>unsigned(allow_keys)) return false;
  uint8_t digest[32];
  hash(src,offsetof(Header,sha256_header),digest);
  if (!merkle::equal32(digest,h.sha256_header)) return false;
#if TC_WORM_GUARD
  constexpr uint32_t worm_size=sizeof(Indexed<worm::Slot>), worm_limit=worm::SLOTS;
#else
  constexpr uint32_t worm_size=1, worm_limit=0;
#endif
  const uint32_t stride[Sections]={sizeof(Indexed<Balance>),sizeof(BookRow),sizeof(Indexed<Cursor>),
      sizeof(Indexed<Session>),sizeof(Indexed<Receipt>),sizeof(Indexed<PendingKey>),sizeof(Indexed<BackupContext>),
#if TC_RANGES
      sizeof(Run),sizeof(Extension),worm_size,sizeof(Indexed<RangeClaim>),sizeof(OpenedKey),sizeof(ChangedKey),sizeof(FalconKey),sizeof(Recipient)};
#else
      sizeof(Run),sizeof(Extension),worm_size,sizeof(OpenedKey),sizeof(ChangedKey),sizeof(FalconKey),sizeof(Recipient)};
#endif
  const uint32_t limit[Sections]={ACCOUNTS,ORDERS,R,h.session_count,h.receipt_count,PENDING_KEYS,BACKUP_CONTEXTS,
#if TC_RANGES
      ORDERS,1,worm_limit,ACCOUNTS*RG_MAX_CLAIMS,OPENED_POOL_CAP,CHANGED_POOL_CAP,FALCON_POOL_CAP,R};
#else
      ORDERS,1,worm_limit,OPENED_POOL_CAP,CHANGED_POOL_CAP,FALCON_POOL_CAP,R};
#endif
  uint64_t end=sizeof(Header);
  for(unsigned k=0;k<Sections;++k) {
    unsigned i=(Opened+k)%Sections;
    const auto& d=h.sections[i];
    if(d.offset!=end || d.stride!=stride[i] || d.count>limit[i] || (h.keys_only && i<Opened && d.count)) return false;
    end+=aligned(uint64_t(d.count)*d.stride);
    if(end>len) return false;
  }
  if(end!=len) return false;
  hash(static_cast<const uint8_t*>(src)+sizeof(Header),len-sizeof(Header),digest);
  if(!merkle::equal32(digest,h.sha256_body)) return false;
  auto idx=[](const auto& r){return r.index;};
  auto owner=[](const auto& r){return r.account;};
  if (!sorted<OpenedKey>(src,h,Opened,R,owner) || !sorted<ChangedKey>(src,h,Changed,2*min(R,ROOT_CHANGE_SLOTS),owner) ||
      !sorted<FalconKey>(src,h,Falcon,2*min(S,FALCON_SLOTS),owner) || !sorted<Recipient>(src,h,Recipients,R,owner)) return false;
  if(h.keys_only) return true;
#if TC_RANGES
  if (!sorted<Indexed<RangeClaim>>(src,h,Ranges,ACCOUNTS*RG_MAX_CLAIMS,idx)) return false;
  for (auto& head : w.held_head) head = NIL;
  for (auto& change : w.slope_changes) change = 0;
#endif
  if(h.sections[Orders].count!=h.live || !sorted<Indexed<Balance>>(src,h,Balances,ACCOUNTS,idx) ||
     !sorted<Indexed<Cursor>>(src,h,Roots,R,idx) || !sorted<Indexed<Session>>(src,h,Sessions,h.session_count,idx) ||
     !sorted<Indexed<Receipt>>(src,h,Receipts,h.receipt_count,idx) || !sorted<Indexed<PendingKey>>(src,h,Pending,PENDING_KEYS,idx) ||
     !sorted<Indexed<BackupContext>>(src,h,Backups,BACKUP_CONTEXTS,idx)) return false;
#if TC_WORM_GUARD
  if(!sorted<Indexed<worm::Slot>>(src,h,WormSlots,worm::SLOTS,idx)) return false;
#endif
#if TC_WORM_GUARD || TC_MAKER_SLOTS
  if(h.sections[Extensions].count!=1) return false;
#else
  if(h.sections[Extensions].count) return false;
#endif
  for(auto& word:w.seen) word=0;
  const auto* orders=section<BookRow>(src,h,Orders);
  uint32_t bid=NIL,ask=NIL;
  uint64_t last_position=0;
  for(uint32_t i=0;i<h.live;++i) {
    const auto& b=orders[i];
    if(b.side>=2 || b.price>=TICKS || !visit_slot(w.seen,b.slot) || b.row.account>=ACCOUNTS || !b.row.remaining) return false;
#if TC_RANGES
    if (b.range) {
      if (rg_bad(b.range,0) || b.row.account == h.rterms.pool) return false;
      w.held_next[i] = w.held_head[b.row.account]; w.held_head[b.row.account] = i;
    }
#endif
    uint32_t level=b.side*TICKS+b.price;
    bool same=i && orders[i-1].side==b.side && orders[i-1].price==b.price;
    if(i && level<orders[i-1].side*TICKS+orders[i-1].price) return false;
    if(b.row.prev!=(same?orders[i-1].slot:NIL)) return false;
    if(!same) last_position=0;
#if TC_MAKER_SLOTS
    if(!(b.row.position>>63))
#endif
    {
      if (b.row.position<=last_position || b.row.position>h.executed) return false;
      last_position=b.row.position;
    }
    bool next=i+1<h.live && orders[i+1].side==b.side && orders[i+1].price==b.price;
    if(b.row.next!=(next?orders[i+1].slot:NIL)) return false;
    if(b.side==BID) bid=b.price; else if(ask==NIL) ask=b.price;
  }
  const auto* runs=section<Run>(src,h,FreeRuns);
  uint32_t free=0,count=h.sections[FreeRuns].count;
  if(h.free_head!=(count?runs[0].first:NIL) || bid!=h.best_bid || ask!=h.best_ask) return false;
  for(uint32_t i=0;i<count;++i) {
    auto r=runs[i];
    if(!r.length || r.first>=ORDERS || r.length>ORDERS-r.first) return false;
    for(uint32_t j=0;j<r.length;++j) if(!visit_slot(w.seen,r.first+j)) return false;
    free+=r.length;
  }
#if TC_RANGES
  // Check the derived state before the pager changes hot-slot ownership.
  const auto* claims = section<Indexed<RangeClaim>>(src,h,Ranges);
  const auto* balances = section<Indexed<Balance>>(src,h,Balances);
  __int128 wg=0, base=0, bound=0;
  for (uint32_t i=0; i<h.sections[Balances].count; ++i) wg+=balances[i].row.net_lots;
  uint32_t next_claim=0;
  for (uint32_t a=0; a<ACCOUNTS; ++a) {
    if (w.held_head[a]==NIL && (next_claim==h.sections[Ranges].count ||
        claims[next_claim].index/RG_MAX_CLAIMS!=a)) continue;
    RangeClaim row[RG_MAX_CLAIMS]{};
    while (next_claim<h.sections[Ranges].count && claims[next_claim].index/RG_MAX_CLAIMS==a) {
      const auto& item=claims[next_claim++];
      const auto c=item.row;
      if (!c.range || !c.lots || rg_bad(c.range,0) || a==h.rterms.pool || !rg_has_pool(h.rterms)) return false;
      row[item.index%RG_MAX_CLAIMS]=c;
      bound+=rg_abs(c.lots)*rg_width(c.range);
      if (c.lots<0) base-=int64_t(c.lots)*rg_width(c.range);
      w.slope_changes[rg_lo(c.range)]+=c.lots;
      w.slope_changes[rg_hi(c.range)]-=int64_t(c.lots);
    }
    RgHolds held{};
    __int128 prem=0;
#if TC_RELIST
    const int64_t k=h.settle.terms.k;
#else
    const int64_t k=CO_K;
#endif
    for (uint32_t i=w.held_head[a]; i!=NIL; i=w.held_next[i]) {
      const auto& b=orders[i];
      if (!rg_hold_delta(held,b.range,b.side,b.row.remaining)) return false;
      prem+=b.row.remaining*rg_rest_prem(b.range,b.price,b.side,h.rterms,k);
    }
    if (prem>INT64_MAX || rg_holds_fit(row,held)!=OK) return false;
  }
  bound+=(wg<0?-wg:wg)*RG_T;
  if ((!rg_has_pool(h.rterms) && wg) || !rg_i64(bound) || base!=h.pool_base) return false;
  __int128 value=base, peak=base, slope=wg;
  for (uint32_t t=0; t<RG_T; ++t) {
    slope+=w.slope_changes[t]; value+=slope;
    if (value>peak) peak=value;
  }
  if (peak!=h.exposure) return false;
#endif
  return free==ORDERS-h.live;
}
template<class T,class Group>
TC_FN void scatter(T* dst,const void* src,const Header& h,Section id,Group g) {
  auto* rows=section<Indexed<T>>(src,h,id);
  for(uint32_t i=g.rank();i<h.sections[id].count;i+=g.size()) dst[rows[i].index]=rows[i].row;
}
template<class Key,class Index,class Group>
TC_FN void load_pool(Key* pool,uint32_t& count,Index index,const void* src,Section id,Group g) {
  for(uint32_t i=g.rank();i<count;i+=g.size()) { index(pool[i].account)=0; pool[i]={}; }
  g.sync();
  uint32_t n=src?static_cast<const Header*>(src)->sections[id].count:0;
  if(src) {
    auto* rows=section<Key>(src,*static_cast<const Header*>(src),id);
    for(uint32_t i=g.rank();i<n;i+=g.size()) { pool[i]=rows[i]; index(rows[i].account)=i+1; }
  }
  g.sync();
  if(!g.rank()) count=n;
  g.sync();
}
template<uint32_t R,class Group>
TC_FN void load_keys(Keys keys,const void* src,Group g) {
  load_pool(opened_keys_pool,opened_key_count,[](uint32_t i)->uint32_t&{return opened_key_index[i];},src,Opened,g);
  load_pool(changed_keys_pool,changed_key_count,[](uint32_t i)->uint32_t&{return changed_key_index[i/2][i%2];},src,Changed,g);
  load_pool(falcon_keys_pool,falcon_key_count,[](uint32_t i)->uint32_t&{return falcon_key_index[i/2][i%2];},src,Falcon,g);
  for(uint32_t i=g.rank();i<R;i+=g.size()) for(auto& b:keys.recipients[i]) b=0;
  g.sync();
  if(src) {
    const auto& h=*static_cast<const Header*>(src);
    auto* rows=section<Recipient>(src,h,Recipients);
    for(uint32_t i=g.rank();i<h.sections[Recipients].count;i+=g.size())
      merkle::copy32(keys.recipients[rows[i].account],rows[i].bytes);
  }
  g.sync();
}
template<uint32_t N,class Leaf,class Group>
TC_FN void build_tree(merkle::Tree<N>& t,Leaf leaf,Group g) {
  for(uint32_t i=g.rank();i<N;i+=g.size()) leaf(i,t.nodes[N+i]);
  for(uint32_t width=N/2;width;width/=2) {
    g.sync();
    for(uint32_t i=g.rank();i<width;i+=g.size())
      merkle::node_hash(t.nodes[2*(width+i)],t.nodes[2*(width+i)+1],t.nodes[width+i]);
  }
  g.sync();
  if(!g.rank()) t.built=1;
}
template<uint32_t R,uint32_t S,uint32_t H,class Group>
TC_FN void restore(State<R,S,H>& s,Keys keys,Runtime& rt,const void* src,Group g
#if TC_SETTLEMENT
                   ,const settle::Ring* ring
#endif
                   ) {
  const Header& h=*static_cast<const Header*>(src);
  clear(s,g); g.sync();
  auto& m=s.market;
  if(!g.rank()) {
    rt=h.runtime; m.market=h.market_id; m.executed=h.executed; m.live=h.live; m.free_head=h.free_head;
    m.best_bid=h.best_bid; m.best_ask=h.best_ask; merkle::copy32(m.digest,h.digest);
    merkle::copy32(s.history,h.history); merkle::copy32(s.opened_root,h.opened_root);
    s.transcript=h.transcript; s.session_count=h.session_count; s.receipt_count=h.receipt_count;
    s.deprecated=h.deprecated; s.backup_count=h.sections[Backups].count; s.pools=h.pools;
#if TC_SPOT
    m.test_faucet=h.test_faucet; m.total_base=h.total_base; m.total_quote=h.total_quote; m.grid_lo=h.grid_lo;
    m.grid_step=h.grid_step; m.grid_lot=h.grid_lot;
    for(int i=0;i<2;++i){m.roll_lots[i]=h.roll_lots[i];m.roll_ticks[i]=h.roll_ticks[i];}
#elif TC_COLLATERAL
    m.test_faucet=h.test_faucet; m.total_collateral=h.total_collateral;
#if TC_RANGES
    m.rterms=h.rterms;
#endif
#endif
#if TC_CREDIT
    m.credit_owner=h.credit_owner; m.credit_limit=h.credit_limit; m.short_d=h.short_d; m.short_r=h.short_r;
#endif
#if TC_ORACLE_CASH
    m.oracle_in=h.oracle_in; m.oracle_out=h.oracle_out;
#endif
#if TC_SETTLEMENT
#if TC_RELIST
    m.k=int64_t(h.settle.terms.k); m.k_pad=0;
#endif
    s.settle=h.settle; s.ring=ring; s.ring_mode=h.ring_mode;
#endif
#if TC_NODE_TIME
    s.node_time=h.node_time;
#endif
#if TC_WORM_GUARD || TC_MAKER_SLOTS
    const auto& e=*section<Extension>(src,h,Extensions);
#if TC_WORM_GUARD
    for(unsigned i=0;i<worm::SENDERS;++i) merkle::copy32(s.worm.senders[i],e.senders[i]);
    s.worm.mark=e.mark; merkle::copy32(s.worm.digest,e.digest);
#endif
#if TC_MAKER_SLOTS
    s.bank=e.bank; s.slot_capacity=h.slot_capacity;
#endif
#endif
  }
#if TC_WORM_GUARD
  for(unsigned i=g.rank();i<worm::SLOTS;i+=g.size()) s.worm.slots[i].owner=worm::NO_OWNER;
#endif
  for(uint32_t i=g.rank();i<2*TICKS;i+=g.size()) m.levels[i/TICKS][i%TICKS]={NIL,NIL};
  g.sync();
#if TC_RANGES
  const auto* claims=section<Indexed<RangeClaim>>(src,h,Ranges);
  for (uint32_t i=g.rank(); i<h.sections[Ranges].count; i+=g.size()) {
    const auto& c=claims[i]; m.claims[c.index/RG_MAX_CLAIMS][c.index%RG_MAX_CLAIMS]=c.row;
  }
#endif
  scatter(m.accounts,src,h,Balances,g); scatter(s.roots,src,h,Roots,g);
  scatter(s.sessions,src,h,Sessions,g); scatter(s.receipts,src,h,Receipts,g);
  scatter(s.pending,src,h,Pending,g); scatter(s.backup,src,h,Backups,g);
#if TC_WORM_GUARD
  scatter(s.worm.slots,src,h,WormSlots,g);
#endif
  const auto* orders=section<BookRow>(src,h,Orders);
  for(uint32_t i=g.rank();i<h.live;i+=g.size()) {
    const auto& b=orders[i]; m.orders[b.slot]=b.row;
#if TC_RANGES
    m.order_range[b.slot]=b.range;
#endif
    if(b.row.prev==NIL) m.levels[b.side][b.price].head=b.slot;
    if(b.row.next==NIL) m.levels[b.side][b.price].tail=b.slot;
  }
  const auto* runs=section<Run>(src,h,FreeRuns);
  for(uint32_t i=g.rank();i<h.sections[FreeRuns].count;i+=g.size()) {
    auto r=runs[i];
    for(uint32_t j=0;j<r.length;++j) {
      uint32_t slot=r.first+j;
      m.orders[slot].prev=NIL;
      m.orders[slot].next=j+1<r.length?slot+1:(i+1<h.sections[FreeRuns].count?runs[i+1].first:NIL);
    }
  }
  load_keys<R>(keys,src,g);
  if(!g.rank()) {
    auto* backups=section<Indexed<BackupContext>>(src,h,Backups);
    for(uint32_t i=0;i<s.backup_count;++i) backup_touch(s,backups[i].index);
#if TC_RANGES
    rg_rebuild_exposure(&m);
#endif
#if TC_COLLATERAL
    co_rebuild(&m);
#endif
  }
#if TC_RANGES
  build_tree(s.kept.trees.ranges,merkle::RangesLeaf{&m},g);
#endif
  build_tree(s.kept.trees.accounts,merkle::AccountsLeaf{&m},g);
  for(unsigned side=0;side<2;++side) build_tree(s.kept.trees.levels[side],merkle::LevelsLeaf{&m,side},g);
  if(!g.rank()) {
    merkle::copy32(s.kept.digest,m.digest);
#if TC_FORMAT_B
    s.kept.executed=m.executed;
#endif
#if TC_MAKER_SLOTS
    uint8_t root[32]; slots::bank_root_kept(s.bank,m,s.bank_kept,root);
#endif
  }
#if TC_AUTH_MERKLE_AUTHORITY
  build_tree(s.auth_kept.roots,[&](uint32_t i,uint8_t* d){auth_roots_leaf(s,i,d);},g);
  build_tree(s.auth_kept.sessions,[&](uint32_t i,uint8_t* d){auth_sessions_leaf(s,i,d);},g);
#endif
  g.sync();
}
template<uint32_t R,uint32_t S,uint32_t H,class Group>
TC_FN bool hydrate(State<R,S,H>& s,Keys keys,Runtime& rt,const void* src,uint64_t len,Work& w,Group g
#if TC_SETTLEMENT
                   ,const settle::Ring* ring=nullptr
#endif
                   ) {
  if(!g.rank()) w.ok=validate<R,S,H>(src,len,w);
  g.sync(); if(!w.ok) return false;
  restore(s,keys,rt,src,g
#if TC_SETTLEMENT
          ,ring
#endif
          );
  return true;
}
#endif  // !TC_UNIFIED
} // namespace tc::market_compress
