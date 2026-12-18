// Part of core_b_live_sink.cu, included only from there, in order
// (inside its anonymous namespace, under TC_CB_TERM_EXTERNAL_API and TC_CB_ROW_PROOFS).
// Holds: the proof pass ring, publishing and promoting a range's proofs, build_row_proofs and
// snapshot_row_proofs.

#if TC_WORM_VM
// Worm VM v2 rows (TC/api-proof/v3; core_b_row_proofs.cuh, worm/worm_vm_proof.cuh): proof_v3[i] marks an applied v2
// row whose leaf the head the sink kept for it remade (it is batched apart from its client's other rows, its entry
// carrying the head), proof_head[i] that head. A v3 entry has no fills, so it and its path fit one datagram.
__device__ uint8_t proof_v3[api::RECORDS], proof_head[api::RECORDS][32];
static_assert(rp::BATCH_HEAD+rp::ENTRY+rp::V3_EXTRA+RECEIPT_PATH*rp::HASH<=rp::PAYLOAD, "a v3 batch holds one v2 row and its path");
#endif

// Row i's client (the ordering module's table; 0 when none is recorded or the build has none).
TC_FN uint64_t proof_client_of(const rp::Board* board, uint32_t k, uint32_t i) {
  if (!board->clients || !board->client_slots || i>=board->client_rows) return 0;
  const uint32_t slot=k%board->client_slots;
  if (*reinterpret_cast<const volatile uint32_t*>(board->owners+slot)!=k+1) return 0;
  return *reinterpret_cast<const volatile uint64_t*>(board->clients+uint64_t(slot)*board->client_rows+i);
}
// What a range's proofs are built from. LiveProofs reads the execution job's own scratch (the engine's results and
// admissions, the fill pool, the materialized requests, the arrival notes) inside the execution job (the inline build,
// TC_TERM_ROW_PROOF_PASS=0); SnapProofs reads the copy the execution job left in the pass's ring (proof_pass below),
// which the next range's execution does not touch.
struct LiveProofs {
  uint32_t index, seq, count, m;
  uint64_t first;
  const uint8_t* root;
  const auth::Request* requests;
  __device__ bool applied(uint32_t i) const { return workload.admissions[i]==auth::APPLIED; }
  __device__ const auth::Result& result(uint32_t i) const { return workload.results[i]; }
  __device__ void arrival(uint32_t i, uint64_t& number, uint32_t& slot) const {
    arrival_get(tc_cb_exec.identity,tc_cb_exec.in.events.start+i,number,slot);
  }
  __device__ bool request_id(uint32_t i, uint8_t* out) const { return proof_request_id(requests[i],out); }
  __device__ uint32_t fills_of(uint32_t i) const { return rf::n[i]; }
  __device__ uint32_t fills_at(uint32_t i) const { return rf::at[i]; }
  __device__ uint32_t pool_size() const { return rf::POOL; }
  __device__ const FillRecord& fill(uint32_t j) const { return rf::pool[j]; }
  __device__ uint64_t client(uint32_t i) const { return proof_client_of(proof_board,index,i); }
#if TC_WORM_VM
  __device__ bool worm_vm_head(uint32_t i, uint8_t* out) const { return auth::worm_vm_head_at(workload.results[i].position,out); }
  __device__ void tick_fields(uint32_t i, uint64_t& number, uint64_t& time) const {
    number=time=0;
    if (workload.results[i].kind==auth::WORM_TICK && requests[i].length<=sizeof(requests[i].bytes))
      auth::worm_vm_tick_fields(requests[i].bytes,requests[i].length,number,time);
  }
#endif
};
// The pass's ring (off the execution path, TC_TERM_ROW_PROOF_PASS=1, the default): `depth` slots after the head, one
// executed range each; the execution job fills slot taken % depth and counts it taken, the pass builds slot
// done % depth and counts it done. The driver reads taken and done and launches the pass when its stream is idle and
// they differ. (`gate` follows taken and is not used since the first card run: a stream blocked in cuStreamWaitValue32
// on it stalled the leader's other streams.) Device memory of the leader's context (one allocation).
namespace proof_pass {
struct alignas(16) Slot {
  uint32_t k, seq, count, m;
  uint64_t first, fills;
  uint8_t root[32];
  Row rows[api::RECORDS];
  FillRecord pool[rf::POOL];
};
struct alignas(64) Ring {
  uint32_t gate, taken, done, depth;
  unsigned long long pad[6];
};
static_assert(sizeof(Ring)==64 && sizeof(Slot)%16==0, "proof pass ring layout");
TC_FN Slot* slot(Ring* ring, uint32_t j) {
  return reinterpret_cast<Slot*>(reinterpret_cast<uint8_t*>(ring)+sizeof(Ring)+uint64_t(j)*sizeof(Slot));
}
TC_FN uint32_t load(uint32_t& word) { return cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(word).load(cuda::memory_order_acquire); }
TC_FN void bump(uint32_t& word) { cuda::atomic_ref<uint32_t,cuda::thread_scope_device>(word).fetch_add(1u,cuda::memory_order_release); }
} // namespace proof_pass
__device__ proof_pass::Ring* proof_ring;
__device__ uint32_t proof_snap_slot, proof_pass_have, proof_seq;
struct SnapProofs {
  const proof_pass::Slot* s;
  uint32_t index, seq, count, m;
  uint64_t first;
  const uint8_t* root;
  __device__ bool applied(uint32_t i) const { return s->rows[i].admission==uint32_t(auth::APPLIED); }
  __device__ const auth::Result& result(uint32_t i) const { return s->rows[i].result; }
  __device__ void arrival(uint32_t i, uint64_t& number, uint32_t& slot) const { number=s->rows[i].number; slot=s->rows[i].slot; }
  __device__ bool request_id(uint32_t i, uint8_t* out) const {
    return s->rows[i].read_id(out);
  }
  __device__ uint32_t fills_of(uint32_t i) const { return s->rows[i].fill_n; }
  __device__ uint32_t fills_at(uint32_t i) const { return s->rows[i].fill_at; }
  __device__ uint32_t pool_size() const { return uint32_t(s->fills); }
  __device__ const FillRecord& fill(uint32_t j) const { return s->pool[j]; }
  __device__ uint64_t client(uint32_t i) const { return s->rows[i].client; }
#if TC_WORM_VM
  __device__ bool worm_vm_head(uint32_t i, uint8_t* out) const { return s->rows[i].read_head(out); }
  __device__ void tick_fields(uint32_t i, uint64_t& number, uint64_t& time) const {
    number=s->rows[i].tick_number; time=s->rows[i].tick_time;
  }
#endif
};

// Publication (core_b_row_proofs.cuh, "Off the execution path"): range k's proofs go on the board only when its
// replies are released (publish_api_results, the outbox's produced passing k: PROMOTED) and the build of k's LAST
// execution is done (BUILT; FAILED when it made none), whichever comes second publishes. A private range the sink
// discarded and executed again got a new sequence number (proof_begin), so the build of the discarded execution
// finds the hand changed and is dropped (SUPERSEDED), never published. Proofs are not consensus state: nothing here
// feeds back into what is executed or certified; a pass that lags only holds the range's replies (LATE).
enum : unsigned long long { HAND_BUILT=1, HAND_FAILED=2, HAND_PROMOTED=4, HAND_FLAGS=7 };
__device__ unsigned long long proof_hand[rp::SLOTS];
__device__ uint32_t proof_built_for[rp::SLOTS], proof_first_row[rp::SLOTS];  // the builder's: k + 1, a row (TEST)
TC_FN unsigned long long proof_key(uint32_t k, uint32_t seq) {
  return (static_cast<unsigned long long>(k+1)<<32)|(static_cast<unsigned long long>(seq&0x1fffffffu)<<3);
}
// Execution job, rank 0: range k is executing (again); returns its execution's sequence number.
__device__ uint32_t proof_begin(uint32_t k) {
  const uint32_t seq=++proof_seq;
  __threadfence();
  atomicExch(&proof_hand[k%rp::SLOTS],proof_key(k,seq));
  return seq;
}
// Whoever comes second (the builder or the release): the span's stamp, then settled.
__device__ void proof_publish(uint32_t k, bool ok) {
  auto* board=proof_board;
  const uint32_t at=k%rp::SLOTS;
  __threadfence();
  if (ok) {
    // TEST ONLY: the reply row of the range's first proved row is changed after its proof was made (the replies wait
    // for this publication, so none has left yet).
    const uint32_t row=*reinterpret_cast<volatile uint32_t*>(&proof_first_row[at]);
    if (k>=row_tamper_from && row!=rp::NONE && api_results) {
      api_results->ranges[k%api::OUTBOX_SLOTS].records[row].notional^=1;
      atomicAdd(&board->counts[rp::TAMPERED],1ull);
    }
    __threadfence();
    atomicExch(&board->spans[at].stamp,k+1);
    atomicMax(&board->produced,k+1);
  }
  __threadfence();
  atomicExch(&board->settled[at],k+1);
}
// The builder (rank 0): execution `seq` of range k is built (ok) or made no proofs.
__device__ void proof_finish(uint32_t k, uint32_t seq, bool ok) {
  auto* hand=&proof_hand[k%rp::SLOTS];
  __threadfence();
  unsigned long long old=atomicAdd(hand,0ull);
  for (;;) {
    if ((old&~HAND_FLAGS)!=proof_key(k,seq)) { atomicAdd(&proof_board->counts[rp::SUPERSEDED],1ull); return; }
    const unsigned long long seen=atomicCAS(hand,old,old|HAND_BUILT|(ok ? 0ull : HAND_FAILED));
    if (seen==old) break;
    old=seen;
  }
  if (old&HAND_PROMOTED) { atomicAdd(&proof_board->counts[rp::LATE],1ull); proof_publish(k,ok); }
}
// The release of range k's replies (publish_api_results, one thread).
__device__ void proof_promote(uint32_t k) {
  if (!proof_board) return;
  auto* hand=&proof_hand[k%rp::SLOTS];
  unsigned long long old=atomicAdd(hand,0ull);
  for (;;) {
    if ((old>>32)!=static_cast<unsigned long long>(k)+1) { proof_publish(k,false); return; }  // never built: none
    if (old&HAND_PROMOTED) return;
    const unsigned long long seen=atomicCAS(hand,old,old|HAND_PROMOTED);
    if (seen==old) break;
    old=seen;
  }
  __threadfence();
  if (old&HAND_BUILT) proof_publish(k,!(old&HAND_FAILED));
}

// A batch's datagram: rows idx-listed (their row numbers in `rows`), at p; returns its length (0: the nodes did not
// come out as counted).
template<typename Src>
static __device__ __noinline__ uint32_t proof_write_batch(const Src& src, uint8_t* p, uint32_t m, const uint32_t* rows,
                                                          uint32_t n, uint32_t nodes) {
  const char tag[]="TC/api-proof/v2";
  for (uint32_t j=0; j<16; ++j) p[j]=j<sizeof(tag) ? tag[j] : 0;
#if TC_WORM_VM
  if (n && proof_v3[rows[0]]) p[14]='3';  // "TC/api-proof/v3": a chain's rows are all v2 rows or none (step 2)
#endif
  auth::write32(p+16,src.index); auth::write32(p+20,m);
  p[24]=uint8_t(n); p[25]=uint8_t(n>>8); p[26]=uint8_t(nodes); p[27]=uint8_t(nodes>>8); auth::write32(p+28,0);
  uint8_t* q=p+rp::BATCH_HEAD;
  uint32_t idx[rp::BATCH_ROWS];
  for (uint32_t a=0; a<n; ++a) {
    const uint32_t i=rows[a], t=proof_leaf[i];
    const auto& r=src.result(i);
    const uint32_t nf=TC_PROOF_RECORDS(r);
    uint64_t number; uint32_t slot;
    src.arrival(i,number,slot);
    auth::write32(q,i); auth::write32(q+4,t); auth::write32(q+8,slot); auth::write32(q+12,nf); auth::write64(q+16,number);
    copy32(q+24,proof_leaves[t]);
    q+=rp::ENTRY;
#if TC_WORM_VM
    if (proof_v3[i]) {  // head 32, number u64, time u64 (a TICK's leader fields; 0 for any other row)
      uint64_t tick_number, tick_time;
      src.tick_fields(i,tick_number,tick_time);
      copy32(q,proof_head[i]); auth::write64(q+32,tick_number); auth::write64(q+40,tick_time);
      q+=rp::V3_EXTRA;
    }
#endif
    for (uint32_t j=0; j<nf; ++j, q+=rp::FILL) {
      const auto& f=src.fill(src.fills_at(i)+j);
      auth::write64(q,f.maker_position); auth::write32(q+8,f.maker_account); auth::write32(q+12,f.price);
      auth::write32(q+16,f.qty); auth::write32(q+20,0);
    }
    idx[a]=t;
  }
  if (proof_multi(m,idx,n,q)!=nodes) return 0;
  return uint32_t(q-p)+nodes*rp::HASH;
}
// Plan one client's chain of rows in a window (head h; proof_next links them in row order), reading only compact
// SoA arrays (proof_next, proof_leaf, proof_fills) and recording each batched datagram at its own first row `r0`,
// so Pass 5 writes all datagrams in parallel across the grid instead of serially per window chain.
static __device__ __noinline__ void proof_plan_chain(uint32_t h, uint32_t m) {
  uint32_t r0=rp::NONE, n=0, sz=rp::BATCH_HEAD, last=0;
  int nodes=0;
  auto close=[&]() {
    proof_parts[r0]=1;
    proof_bytes[r0]=sz+uint32_t(nodes)*rp::HASH;
    proof_batch_n[r0]=uint8_t(n);
    proof_batch_nodes[r0]=uint16_t(nodes);
    r0=rp::NONE; n=0; sz=rp::BATCH_HEAD;
  };
  for (uint32_t i=h; i!=rp::NONE; i=proof_next[i]) {
#if TC_WORM_VM
    const uint32_t t=proof_leaf[i], e=rp::ENTRY+proof_fills[i]*rp::FILL+(proof_v3[i] ? rp::V3_EXTRA : 0u);
#else
    const uint32_t t=proof_leaf[i], e=rp::ENTRY+proof_fills[i]*rp::FILL;
#endif
    int more=n && t>last ? nodes+proof_added_nodes(m,last,t) : 0;
    if (n && (t<=last || n==rp::BATCH_ROWS || sz+e+uint32_t(more)*rp::HASH>rp::PAYLOAD)) close();
    if (!n) { r0=i; more=int(proof_solo_nodes(m,t)); }
    ++n; sz+=e; nodes=more; last=t;
  }
  if (n) close();
}
#if TC_WORM_VM
// An applied v2 row (kinds 19-23, control 0): its event leaf binds H(pad32("amoeba/tensor/worm-vm-leaf/v2") || request
// id || the manifest head after it) in place of the id (worm/worm_vm_auth.cuh worm_vm_leaf_at). `id` becomes that
// bound, from the head the sink kept for the row's position (proof_head[i]); false when it kept none, and the row goes
// unproven. The head is never taken on trust: the leaf it makes must still be the receipt's (step 1). Any other row:
// `id` unchanged.
template<typename Src>
static __device__ __noinline__ bool proof_worm_vm_bind(const Src& src, uint32_t i, const auth::Result& r, uint8_t* id) {
  proof_v3[i]=0;
  if (r.control || !auth::worm_vm_leaf_kind(r.kind)) return true;
  if (!src.worm_vm_head(i,proof_head[i])) return false;
  const char domain[32]="amoeba/tensor/worm-vm-leaf/v2";
  uint8_t bound[32];
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,id,32); sha_update(&h,proof_head[i],32); sha_final(&h,bound);
  copy32(id,bound);
  proof_v3[i]=1;
  return true;
}
#endif
// Range src.index's proofs into the board's arena (the whole grid). Rank 0 ends it with proof_finish.
template<typename G, typename Src> __device__ void build_row_proofs(G g, const Src& src) {
  auto* board=proof_board;
  const uint32_t index=src.index, count=src.count, rank=g.rank(), size=g.size(), m=src.m;
  const uint64_t first=src.first;
  if (!rank) { proof_good=m<=api::RECORDS && count<=api::RECORDS; proof_started=now_ns(); }
  g.sync();
  // 1. The tree's leaves from the engine's event leaves (core_b_exec.cuh exec_walk), and each row's own check.
  for (uint32_t i=rank; i<count && i<api::RECORDS; i+=size) {
    proof_parts[i]=proof_bytes[i]=0; proof_kind[i]=0; proof_applied[i]=0; proof_is_sub[i]=0;
    proof_batch_n[i]=0; proof_batch_nodes[i]=0; proof_next[i]=rp::NONE;
#if TC_WORM_VM
    proof_v3[i]=0;
#endif
    if (!src.applied(i)) continue;
    proof_applied[i]=1;
    const auto& r=src.result(i);
    if (r.position<first || r.position-first>=m || i>=rf::EVENTS) { proof_good=0; continue; }
    const uint32_t t=uint32_t(r.position-first);
    uint64_t number; uint32_t slot;
    src.arrival(i,number,slot);
    merkle::b::receipt_leaf(r.history,number,slot,proof_leaves[t]);
#if TC_WORM_VM
    // An applied tick's placements (auth::record worm_vm_placed, 9 December): the next r.trade.rested positions after
    // its own, each leaf coreb's placement_leaf (the tick id and its index; the sink's receipts hold the same bytes),
    // in the tree with the TICK row's arrival. The TICK row itself is proven below as any v2 row (TC/api-proof/v3: its
    // leaf binds the manifest head the sink kept for it).
    if (r.kind==auth::WORM_TICK) {
      if (uint64_t(t)+r.trade.rested>=m) { proof_good=0; continue; }
      for (uint32_t j=1; j<=r.trade.rested; ++j) {
        uint8_t placed[32];
#if TC_UNIFIED_WORM_VM
        // A unified chain's placements bind the section's tick id (auth/record.cuh worm_uni_placed).
        tc_worm::coreb::placement_leaf(r.trade.position,j,placed);
#else
        tc_worm::coreb::placement_leaf(r.position,j,placed);
#endif
        merkle::b::receipt_leaf(placed,number,slot,proof_leaves[t+j]);
      }
    }
#endif
    // The row's event leaf again from what the client holds: its request, the fills, the reply row's head.
    uint8_t id[32], leaf[32];
    Outcome o{}; o.position=r.position; o.status=r.trade.status; o.reason=r.trade.reason; o.fills=r.trade.fills;
    o.filled=r.trade.filled; o.rested=r.trade.rested; o.notional=r.trade.notional;
#if TC_UNIFIED
    // The unified engine (contract 14.1, 14.9, 20.5): the leaf of a row the engine formed (TRADE, CASH, IMPORT, a kind 12
    // or 23 deposit) binds its outcome's position, the section's, which the reply carries in control | pad << 32; a
    // control row's outcome holds the chain's (control_leaf). r.position, the chain's, remade no such row's leaf once
    // the two counts parted (card run 12102334: every one went unproven and its client never had it released).
    o.position=r.trade.position;
#endif
    const uint32_t nf=TC_PROOF_RECORDS(r), at=src.fills_at(i);
    const bool have=!nf || (src.fills_of(i)==nf && at!=rf::NONE && at+nf<=src.pool_size());
    if (!have || !src.request_id(i,id) ||
#if TC_WORM_VM
        !proof_worm_vm_bind(src,i,r,id) ||
#endif
#if TC_CREDIT || TC_UNIFIED_WORM_VM
        !proof_event_leaf(id,nf ? &src.fill(at) : nullptr,nf,&o,leaf) ||
#else
        !merkle::b::event_leaf(id,nf ? &src.fill(at) : nullptr,nf,&o,merkle::b::RUNTIME_LEAF,leaf) ||
#endif
        !equal(leaf,r.history,32)) continue;
    proof_leaf[i]=t;
    proof_fills[i]=nf;
    proof_client[i]=src.client(i);
#if TC_WORM_VM
    // A v3 entry (a v2 row has no fills) and its multi-proof fit one datagram (the static_assert above); were they not
    // to, the row would go unproven: TC/api-proof/v1 parts carry no head.
    if (proof_v3[i]) {
      if (rp::BATCH_HEAD+rp::ENTRY+rp::V3_EXTRA+nf*rp::FILL+proof_solo_nodes(m,t)*rp::HASH<=rp::PAYLOAD) proof_kind[i]=2;
      continue;
    }
#endif
    if (rp::BATCH_HEAD+rp::ENTRY+nf*rp::FILL+proof_solo_nodes(m,t)*rp::HASH<=rp::PAYLOAD) { proof_kind[i]=2; continue; }
    const uint32_t depth=proof_path_depth(m,t), f0=proof_first_fills(depth);
    const uint32_t more=nf>f0 ? (nf-f0+PROOF_MORE_FILLS-1)/PROOF_MORE_FILLS : 0;
    proof_kind[i]=1;
    proof_depth[i]=depth;
    proof_parts[i]=1+more;
    proof_bytes[i]=(1+more)*rp::HEAD+depth*rp::HASH+nf*rp::FILL;
  }
  g.sync();
  if (!proof_good) {
    if (!rank) { atomicAdd(&board->counts[rp::ROOT_MISMATCH],1ull); proof_finish(index,src.seq,false); }
    return;
  }
  for (uint32_t level=1; m>>level; ++level) { window_level(proof_leaves,proof_nodes,m,level,rank,size); g.sync(); }
  // 2. Each batched row's chain: the next row of its client in its window (marking non-heads in O(1)). With the VM, of
  // its client and its format: v2 rows (TC/api-proof/v3) chain apart from the client's other rows.
  for (uint32_t i=rank; i<count; i+=size) {
    if (proof_kind[i]!=2) continue;
    const uint32_t start=i&~(rp::WINDOW-1);
    for (uint32_t j=i; j-->start;)
#if TC_WORM_VM
      if (proof_kind[j]==2 && proof_client[j]==proof_client[i] && proof_v3[j]==proof_v3[i]) { proof_next[j]=i; proof_is_sub[i]=1; break; }
#else
      if (proof_kind[j]==2 && proof_client[j]==proof_client[i]) { proof_next[j]=i; proof_is_sub[i]=1; break; }
#endif
  }
  g.sync();
  // 3. Each chain's head plans its datagrams from compact SoA arrays, placing each datagram at its own first row.
  for (uint32_t i=rank; i<count; i+=size) {
    if (proof_kind[i]==2 && !proof_is_sub[i]) proof_plan_chain(i,m);
  }
  g.sync();
  // 4. Parallel 2-level block prefix scan + receipt root verification and arena allocation.
  __shared__ uint32_t sw_p[33], sw_b[33], sw_u[32], sw_r[32], sw_f[32];
  const uint32_t nb=gridDim.x<PROOF_MAX_BLOCKS ? gridDim.x : PROOF_MAX_BLOCKS;
  const uint32_t tid=threadIdx.x, bdim=blockDim.x;
  const uint32_t lane=tid&31u, warp=tid>>5, nwarps=(bdim+31u)>>5;
  const uint32_t warp_lanes=(bdim-(warp<<5))<32u ? (bdim-(warp<<5)) : 32u;
  const unsigned wmask=warp_lanes==32u ? 0xffffffffu : ((1u<<warp_lanes)-1u);
  const uint32_t b_lo=blockIdx.x<nb ? (blockIdx.x*count)/nb : 0u;
  const uint32_t b_hi=blockIdx.x<nb ? ((blockIdx.x+1u)*count)/nb : 0u;
  if (blockIdx.x<nb) {
    uint32_t lp=0, lb=0, lu=0, lr=0, lf=rp::NONE;
    for (uint32_t i=b_lo+tid; i<b_hi; i+=bdim) {
      lp+=proof_parts[i]; lb+=proof_bytes[i];
      if (proof_kind[i]) { ++lr; if (lf==rp::NONE) lf=i; }
      else if (proof_applied[i]) ++lu;
    }
    for (uint32_t off=16; off>0; off>>=1) {
      const uint32_t np=__shfl_down_sync(wmask,lp,off), nb_=__shfl_down_sync(wmask,lb,off);
      const uint32_t nu=__shfl_down_sync(wmask,lu,off), nr=__shfl_down_sync(wmask,lr,off);
      const uint32_t nf_=__shfl_down_sync(wmask,lf,off);
      if (lane+off<warp_lanes) { lp+=np; lb+=nb_; lu+=nu; lr+=nr; if (nf_<lf) lf=nf_; }
    }
    if (!lane) { sw_p[warp]=lp; sw_b[warp]=lb; sw_u[warp]=lu; sw_r[warp]=lr; sw_f[warp]=lf; }
    __syncthreads();
    if (!tid) {
      uint32_t sp=0, sb=0, su=0, sr=0, sf=rp::NONE;
      for (uint32_t w=0; w<nwarps; ++w) {
        sp+=sw_p[w]; sb+=sw_b[w]; su+=sw_u[w]; sr+=sw_r[w];
        if (sw_f[w]<sf) sf=sw_f[w];
      }
      proof_blk_parts[blockIdx.x]=sp; proof_blk_bytes[blockIdx.x]=sb;
      proof_blk_unproven[blockIdx.x]=su; proof_blk_rows[blockIdx.x]=sr;
      proof_blk_first[blockIdx.x]=sf;
    }
  }
  g.sync();
  if (!rank) {
    uint8_t root[32];
    if (m) window_range(proof_leaves,proof_nodes,m,0,m,root); else proposal::empty_root(root);
    auto& span=board->spans[index%rp::SLOTS];
    // (Nothing published range index yet: its stamp goes up only after this build. The slot's older range, if the
    // ordering module still repairs it, loses its proofs here, as before.)
    span.stamp=0;
    const bool matched=equal(root,src.root,32);
    if (!matched) { proof_good=0; atomicAdd(&board->counts[rp::ROOT_MISMATCH],1ull); }
    uint32_t parts=0, unproven=0, total_rows=0, first_row=rp::NONE; uint64_t bytes=0;
    for (uint32_t b=0; b<nb && proof_good; ++b) {
      const uint32_t bp=proof_blk_parts[b], bb=proof_blk_bytes[b];
      proof_blk_parts[b]=parts; proof_blk_bytes[b]=uint32_t(bytes);
      parts+=bp; bytes+=bb;
      unproven+=proof_blk_unproven[b]; total_rows+=proof_blk_rows[b];
      if (proof_blk_first[b]<first_row) first_row=proof_blk_first[b];
    }
    proof_total_rows=total_rows;
    proof_table=parts*uint32_t(sizeof(rp::Part));
    const uint64_t need=proof_table+bytes, cap=board->capacity;
    uint64_t at=board->written;
    if (at%cap+need>cap) at+=cap-at%cap;
    // Never over a span the ordering module has not finished sending (the outbox's released cursor), nor over one
    // built and waiting for its range's release.
    const uint32_t released=atomicAdd(&api_results->released,0u);
    for (uint32_t k=released; k<index && proof_good; ++k) {
      const auto& old=board->spans[k%rp::SLOTS];
      if (proof_built_for[k%rp::SLOTS]==k+1 && at+need>old.offset+cap) proof_good=0;
    }
    if (proof_good && need>cap) proof_good=0;
    if (!proof_good) {
      if (matched) atomicAdd(&board->counts[rp::ARENA_FULL],1ull);
      proof_finish(index,src.seq,false);
    } else {
      proof_offset=at;
      span.parts=parts; span.offset=at; span.bytes=need;
      proof_first_row[index%rp::SLOTS]=first_row;
      atomicAdd(&board->counts[rp::UNPROVEN_ROWS],static_cast<unsigned long long>(unproven));
    }
  }
  g.sync();
  if (!proof_good) return;
  if (blockIdx.x<nb) {
    uint32_t base_p=proof_blk_parts[blockIdx.x], base_b=proof_blk_bytes[blockIdx.x];
    for (uint32_t chunk=b_lo; chunk<b_hi; chunk+=bdim) {
      const uint32_t idx=chunk+tid;
      const uint32_t vp=idx<b_hi ? proof_parts[idx] : 0u;
      const uint32_t vb=idx<b_hi ? proof_bytes[idx] : 0u;
      uint32_t sp=vp, sb=vb;
      for (uint32_t off=1; off<32; off<<=1) {
        const uint32_t ap=__shfl_up_sync(wmask,sp,off);
        const uint32_t ab=__shfl_up_sync(wmask,sb,off);
        if (lane>=off) { sp+=ap; sb+=ab; }
      }
      if (lane==warp_lanes-1) { sw_p[warp]=sp; sw_b[warp]=sb; }
      __syncthreads();
      if (!tid) {
        uint32_t cp=0, cb=0;
        for (uint32_t w=0; w<nwarps; ++w) {
          const uint32_t wp=sw_p[w], wb=sw_b[w];
          sw_p[w]=cp; sw_b[w]=cb;
          cp+=wp; cb+=wb;
        }
        sw_p[nwarps]=cp; sw_b[nwarps]=cb;
      }
      __syncthreads();
      if (idx<b_hi) {
        proof_part_base[idx]=base_p+sw_p[warp]+sp-vp;
        proof_byte_base[idx]=base_b+sw_b[warp]+sb-vb;
      }
      base_p+=sw_p[nwarps]; base_b+=sw_b[nwarps];
      __syncthreads();
    }
  }
  g.sync();
  // 5. The datagrams, side by side: every v2 datagram written in parallel by its own thread, and v1 parts per row.
  uint8_t* span_bytes=rp::arena(board)+proof_offset%board->capacity;
  auto* table=reinterpret_cast<rp::Part*>(span_bytes);
  for (uint32_t i=rank; i<count; i+=size) {
    if (!proof_parts[i]) continue;
    if (proof_kind[i]==2) {
      uint32_t rows[rp::BATCH_ROWS];
      const uint32_t n=proof_batch_n[i], nodes=proof_batch_nodes[i];
      uint32_t cur=i, k=0;
      for (; k<n && cur!=rp::NONE; ++k, cur=proof_next[cur]) rows[k]=cur;
      if (!n || k!=n) { atomicExch(&proof_good,0u); continue; }
      const uint32_t off=proof_table+proof_byte_base[i], expect=proof_bytes[i];
      const uint32_t wrote=proof_write_batch(src,span_bytes+off,m,rows,n,nodes);
      if (wrote!=expect) atomicExch(&proof_good,0u);
      table[proof_part_base[i]]={rows[0],off,expect,rows[n-1]};
      continue;
    }
    const auto& r=src.result(i);
    const uint32_t t=uint32_t(r.position-first), depth=proof_depth[i], nf=TC_PROOF_RECORDS(r), parts=proof_parts[i];
    uint64_t number; uint32_t slot;
    src.arrival(i,number,slot);
    uint32_t offset=proof_table+proof_byte_base[i], fill=0;
    for (uint32_t part=0; part<parts; ++part) {
      const uint32_t here=part ? 0u : depth, fills=min(nf-fill,part ? PROOF_MORE_FILLS : proof_first_fills(depth));
      uint8_t* p=span_bytes+offset;
      const char tag[]="TC/api-proof/v1";
      for (uint32_t j=0; j<16; ++j) p[j]=j<sizeof(tag) ? tag[j] : 0;
      auth::write32(p+16,index); auth::write32(p+20,i);
      p[24]=uint8_t(part); p[25]=uint8_t(part>>8); p[26]=uint8_t(parts); p[27]=uint8_t(parts>>8);
      auth::write32(p+28,t); auth::write32(p+32,m); auth::write32(p+36,slot); auth::write64(p+40,number);
      auth::write32(p+48,nf); auth::write32(p+52,fill); auth::write32(p+56,fills); auth::write32(p+60,here);
      uint8_t* q=p+rp::HEAD;
      for (uint32_t j=0; j<fills; ++j, q+=rp::FILL) {
        const auto& f=src.fill(src.fills_at(i)+fill+j);
        auth::write64(q,f.maker_position); auth::write32(q+8,f.maker_account); auth::write32(q+12,f.price);
        auth::write32(q+16,f.qty); auth::write32(q+20,0);
      }
      if (here) {
        uint32_t written=0;
        if (!window_path(proof_leaves,proof_nodes,m,t,reinterpret_cast<uint8_t(*)[32]>(q),written) || written!=depth)
          atomicExch(&proof_good,0u);
        q+=depth*rp::HASH;
      }
      const uint32_t length=uint32_t(q-p);
      table[proof_part_base[i]+part]={i,offset,length,i};
      offset+=length; fill+=fills;
    }
  }
  g.sync();
  if (!rank) {
    const auto& span=board->spans[index%rp::SLOTS];
    if (!proof_good) { atomicAdd(&board->counts[rp::ROOT_MISMATCH],1ull); proof_finish(index,src.seq,false); return; }
    board->written=span.offset+span.bytes;
    proof_built_for[index%rp::SLOTS]=index+1;
    auto* c=board->counts;
    atomicAdd(&c[rp::RANGES],1ull); atomicAdd(&c[rp::PARTS],static_cast<unsigned long long>(span.parts));
    atomicAdd(&c[rp::BYTES],static_cast<unsigned long long>(span.bytes));
    atomicAdd(&c[rp::ROWS],static_cast<unsigned long long>(proof_total_rows));
    c[rp::FILL_OVERFLOW]=rf::overflow;
    atomicAdd(&c[rp::BUILD_NS],static_cast<unsigned long long>(now_ns()-proof_started));
    proof_finish(index,src.seq,true);
  }
}
// The execution job's whole share of range `index`'s proofs with the pass on (the whole grid, after its results are
// final): a copy of what the build reads into the ring's next slot, then taken + 1 (the pass's gate). With the ring
// full (the pass ring's depth ranges behind) the range goes without proofs (SKIPPED) and execution goes on.
template<typename G> __device__ void snapshot_row_proofs(G g, uint32_t index) {
  auto* ring=proof_ring;
  auto* board=proof_board;
  const auto& job=tc_cb_exec;
  const uint32_t rank=g.rank(), size=g.size(), count=job.in.count;
  uint64_t started=0;
  if (!rank) {
    started=now_ns();
    const uint32_t seq=proof_begin(index), taken=ring->taken, done=proof_pass::load(ring->done);
    if (taken-done>=ring->depth || count>api::RECORDS || rf::used>rf::POOL) {
      proof_snap_slot=rp::NONE;
      atomicAdd(&board->counts[rp::SKIPPED],1ull);
      proof_finish(index,seq,false);
    } else {
      proof_snap_slot=taken%ring->depth;
      auto* s=proof_pass::slot(ring,proof_snap_slot);
      s->k=index; s->seq=seq; s->count=count; s->m=uint32_t(job.out.result.applied);
      s->first=job.parent_executed+1; s->fills=rf::used;
      copy32(s->root,job.out.result.receipt_root);
    }
  }
  g.sync();
  const uint32_t at=proof_snap_slot;
  if (at==rp::NONE) return;
  auto* s=proof_pass::slot(ring,at);
  const auth::Request* requests=job.in.events;
  for (uint32_t i=rank; i<count; i+=size) {
    auto& row=s->rows[i];
    row.admission=uint32_t(workload.admissions[i]);
    row.result=workload.results[i];
    arrival_get(job.identity,job.in.events.start+i,row.number,row.slot);
    row.client=proof_client_of(board,index,i);
    row.fill_at=i<rf::EVENTS ? rf::at[i] : rf::NONE;
    row.fill_n=i<rf::EVENTS ? rf::n[i] : 0;
    row.snapshot_id(requests[i], live_committed(validator));
#if TC_WORM_VM
    row.snapshot_worm_vm(requests[i]);
#endif
  }
  {
    const uint64_t words=s->fills*(sizeof(FillRecord)/8);
    const auto* from=reinterpret_cast<const uint64_t*>(rf::pool);
    auto* to=reinterpret_cast<uint64_t*>(s->pool);
    for (uint64_t w=rank; w<words; w+=size) to[w]=from[w];
  }
  g.sync();
  if (!rank) {
    __threadfence_system();
    proof_pass::bump(ring->taken);
    atomicMax(&ring->gate,ring->taken);
    __threadfence_system();
    atomicAdd(&board->counts[rp::SNAPSHOT_NS],static_cast<unsigned long long>(now_ns()-started));
  }
}
