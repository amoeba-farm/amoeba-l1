// Part of core_b_exec.cuh, included only from there (inside namespace tc::consensus::coreb; under #if TC_CORE_B).
// The grid side's signature checks: the wide Ed25519 base and joint comb, the dense verifier (namespace dense),
// sparse retry facts, session and Falcon facts, and the deferred grant proofs (TC_CB_DEFER_GRANT_PROOF).

// ---- grid side -----------------------------------------------------------------------------------------------
#if TC_ED25519_WIDE_BASE
__device__ bool tc_exec_wide_base;
#if TC_ED25519_RADIX_SEARCH
__device__ uint32_t tc_exec_fixed_radix;
#endif
#endif
#if TC_ED25519_JOINT_COMB
namespace joint_ed = crypto::ed25519::joint;
constexpr uint32_t JOINT_SESSIONS = 8;
__device__ bool tc_joint_enabled;
__device__ bool tc_key_radix8;
__device__ bool tc_private_key_workspace;
__device__ uint32_t tc_prepared_arithmetic;
__device__ uint64_t tc_key_radix_hits;
// One ready bit is owned by the last row worker for that immutable key.
__device__ uint32_t tc_joint_ready;
__device__ uint32_t tc_joint_row_count[JOINT_SESSIONS];
__device__ uint32_t tc_joint_snapshot_count;
#if !TC_CB_LAZY_KEY_TABLES
__device__ crypto::ed25519::ref10::ge_precomp tc_wide_key_rows[JOINT_SESSIONS][32][128];
#endif
__device__ uint32_t* tc_joint_snapshot_signal;
__device__ crypto::ed25519::fast::KeyTable<2> tc_joint_snapshot[JOINT_SESSIONS];

struct OpeningKeyGeneration { uint64_t id, granted_at; uint32_t account; };
__device__ OpeningKeyGeneration tc_opening_key_gen[JOINT_SESSIONS];

TC_FN uint32_t joint_ready_mask() {
  return cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(tc_joint_ready)
      .load(cuda::memory_order_acquire);
}
#if !TC_CB_LAZY_KEY_TABLES
__device__ crypto::ed25519::ref10::ge_precomp
    tc_joint_rows[JOINT_SESSIONS][joint_ed::ROWS][joint_ed::ENTRIES];
#endif
#endif
namespace dense {
namespace r=crypto::ed25519::ref10;
constexpr unsigned N=8192;
__device__ unsigned mode,skip_memo,active[N];
__device__ unsigned long long recomputed;
__device__ unsigned long long counts[4];
__device__ int32_t xyz[3][10][N];
__device__ const uint8_t* signature[N];

__device__ unsigned denominator_mode;
__device__ unsigned long long product_groups, product_fallbacks;
__device__ r::fe quartet_product[N / 4], quartet_inverse[N / 4];
__device__ uint8_t quartet_status[N / 4];

extern "C" __global__ void tc_denominator_mode(unsigned mode, unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (!tc_cb_replay && mode <= 2) denominator_mode = mode;
  out[0] = denominator_mode;
}

extern "C" __global__ void tc_denominator_stats(unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0] = denominator_mode;
  out[1] = product_groups;
  out[2] = product_fallbacks;
}

template<unsigned Width, bool ProductCheck, bool LocalVerdict=false>
__device__ __noinline__ unsigned product_errors(unsigned group, unsigned stride, unsigned first, unsigned stop,
                                                 parallel::VerificationFact* facts, const r::fe* prepared = nullptr) {
  r::fe prefix[Width], z[Width], product, inv;
  bool used = false, nz[Width], need[Width];
  r::fe_1(product);
  for (unsigned j = 0; j < Width; ++j) {
    const unsigned i = first + group + j * stride;
    need[j] = i < stop && active[i];
    used |= need[j];
    r::fe_1(z[j]);
    r::fe_copy(prefix[j], product);
    if (need[j])
      for (unsigned limb = 0; limb < 10; ++limb) z[j][limb] = xyz[2][limb][i];
    if constexpr (!ProductCheck) {
      nz[j] = r::fe_isnonzero(z[j]);
      if (!nz[j]) r::fe_1(z[j]);
    }
    if (j == 0) r::fe_copy(product, z[j]);
    else r::fe_mul(product, product, z[j]);
  }
  if (!used) return 0;
  if constexpr (ProductCheck) {
    // A field product is nonzero exactly when every factor is nonzero.
    // Preserve the original zero-Z encoding for mixed or invalid groups.
    if ((LocalVerdict || !prepared) && !r::fe_isnonzero(product)) {
      atomicAdd(&product_fallbacks, 1ULL);
      return product_errors<Width, false, LocalVerdict>(group, stride, first, stop, facts);
    }
  }
  if constexpr (LocalVerdict) {
    r::fe_invert(inv, product);
  } else {
    if (prepared) r::fe_copy(inv, *prepared);
    else r::fe_invert(inv, product);
  }
  unsigned errors = 0;
  for (int j = Width - 1; j >= 0; --j) {
    r::fe iz;
    if (j > 0) {
      r::fe_mul(iz, inv, prefix[j]);
      r::fe_mul(inv, inv, z[j]);
    } else {
      r::fe_copy(iz, inv);
    }
    if (!need[j]) continue;
    if constexpr (!ProductCheck) if (!nz[j]) r::fe_0(iz);
    const unsigned i = first + group + unsigned(j) * stride;
    r::fe x, y;
    for (unsigned limb = 0; limb < 10; ++limb) {
      x[limb] = xyz[0][limb][i];
      y[limb] = xyz[1][limb][i];
    }
    r::fe_mul(x, x, iz);
    r::fe_mul(y, y, iz);
    uint8_t enc[32];
    r::fe_tobytes(enc, y);
    enc[31] ^= r::fe_isnegative(x) << 7;
    const bool valid = crypto::ed25519::crypto_verify_32(enc, signature[i]) == 0;
    if constexpr (!LocalVerdict) {
      if (facts) facts[i].valid = valid;
    }
    errors += !valid;
  }
  return errors;
}

template<unsigned Width>
TC_FN unsigned product_group_count(unsigned count) {
  return ((count + 32 * Width - 1) / (32 * Width)) * 32;
}

TC_FN unsigned product_wave_rank(unsigned rank) {
  if (blockDim.x % 32) return rank;
  return ((threadIdx.x / 32) * gridDim.x + blockIdx.x) * 32 + threadIdx.x % 32;
}

template<unsigned Width, bool LocalVerdict=false>
__device__ __noinline__ void finish_product(unsigned rank, unsigned size, unsigned first, unsigned stop,
                                           unsigned* failure, parallel::VerificationFact* facts) {
  const unsigned stride = product_group_count<Width>(stop - first);
  if (!rank) product_groups += stride;
  for (unsigned group = rank; group < stride; group += size) {
    const unsigned errors = product_errors<Width, true, LocalVerdict>(group, stride, first, stop, facts);
    if (errors) {
      if (failure) atomicOr(failure, 1u);
      atomicAdd(&counts[3], static_cast<unsigned long long>(errors));
    }
  }
}

#if TC_CB_SPARSE_NORMALIZATION
// One cooperative execution job owns dense scratch. During an adaptive
// attempt the opening pass clears every active mark before arming this map.
constexpr unsigned RESIDUAL_WARP = 32;
__device__ unsigned residual_groups, residual_points, residual_map[N / 4 / 32];

TC_FN void record_residual(unsigned i) {
  const unsigned groups = residual_groups;
  if (!groups) return;
  const unsigned quartet = i % groups;
  atomicOr(&residual_map[quartet / 32], 1u << (quartet % 32));
  const unsigned lanes = __activemask();
  if (threadIdx.x % 32 == unsigned(__ffs(lanes) - 1))
    atomicAdd(&residual_points, unsigned(__popc(lanes)));
}

// The caller has joined both producers. Use the original quartet layout for
// the remaining points, including the original zero-denominator fallback.
// Beyond one warp of points, keep the full forest's shared inversions.
TC_FN bool finish_residual(unsigned rank, unsigned size, unsigned stop, unsigned* failure,
                            parallel::VerificationFact* facts) {
  const unsigned groups = residual_groups;
  if (!groups) return false;
  const unsigned points = residual_points;
  if (points > RESIDUAL_WARP) return false;
  if (!points) return true;
  for (unsigned q = rank; q < groups; q += size) {
    if (!(residual_map[q / 32] & (1u << (q % 32)))) continue;
    const unsigned errors = product_errors<4, true>(q, groups, 0, stop, facts);
    if (errors) {
      if (failure) atomicOr(failure, 1u);
      atomicAdd(&counts[3], static_cast<unsigned long long>(errors));
    }
  }
  return true;
}
#endif

__device__ void save(unsigned i,const r::ge_p2& p,const uint8_t* sig) {
  for(unsigned k=0;k<10;++k){xyz[0][k][i]=p.X[k];xyz[1][k][i]=p.Y[k];xyz[2][k][i]=p.Z[k];}
  signature[i]=sig;active[i]=1;
#if TC_CB_SPARSE_NORMALIZATION
  record_residual(i);
#endif
}

// Take one inversion for up to eight four-point groups, with independent
// loads, field products, and canonical encoding checks on the two sides.
__device__ __noinline__ void finish_forest(parallel::GridGroup grid, unsigned first, unsigned stop,
                                           unsigned* failure, parallel::VerificationFact* facts) {
  constexpr uint32_t BRANCHES = 8;
  const uint32_t groups = product_group_count<4>(stop - first);
  const uint32_t trees = groups / BRANCHES, rank = grid.task_rank(), lanes = grid.size();
  if (!rank) product_groups += groups;
  for (uint32_t q = rank; q < groups; q += lanes) {
    r::fe product;
    r::fe_1(product);
    bool used = false;
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t i = first + q + groups * j;
      if (i >= stop || !active[i]) continue;
      r::fe z;
      for (uint32_t limb = 0; limb < 10; ++limb) z[limb] = xyz[2][limb][i];
      if (used) r::fe_mul(product, product, z);
      else r::fe_copy(product, z);
      used = true;
    }
    const bool zero = used && !r::fe_isnonzero(product);
    quartet_status[q] = zero ? 2 : uint8_t(used);
    if (zero) r::fe_1(quartet_product[q]);
    else r::fe_copy(quartet_product[q], product);
  }
  grid.sync();
  for (uint32_t a = rank; a < trees; a += lanes) {
    r::fe prefix[BRANCHES], product, inverse;
    r::fe_1(product);
    bool used = false;
    for (uint32_t j = 0; j < BRANCHES; ++j) {
      const uint32_t q = a + j * trees;
      r::fe_copy(prefix[j], product);
      if (quartet_status[q] != 1) continue;
      r::fe_mul(product, product, quartet_product[q]);
      used = true;
    }
    if (!used) continue;
    r::fe_invert(inverse, product);
    for (uint32_t j = BRANCHES; j-- > 0;) {
      const uint32_t q = a + j * trees;
      if (quartet_status[q] != 1) continue;
      r::fe_mul(quartet_inverse[q], inverse, prefix[j]);
      r::fe_mul(inverse, inverse, quartet_product[q]);
    }
  }
  grid.sync();
  for (uint32_t q = rank; q < groups; q += lanes) {
    if (!quartet_status[q]) continue;
    unsigned errors;
    if (quartet_status[q] == 2) {
      atomicAdd(&product_fallbacks, 1ull);
      errors = product_errors<4, false>(q, groups, first, stop, facts);
    } else {
      errors = product_errors<4, true>(q, groups, first, stop, facts, &quartet_inverse[q]);
    }
    if (errors) {
      if (failure) atomicOr(failure, 1u);
      atomicAdd(&counts[3], static_cast<unsigned long long>(errors));
    }
  }
}

__device__ __noinline__ void finish(unsigned rank,unsigned size,unsigned first,unsigned stop,unsigned* failure,
                                    parallel::VerificationFact* facts=nullptr, bool prepared=false){
  const unsigned count = stop - first;
  const unsigned groups = product_group_count<4>(count);
  // A complete prepared bank can finish a single product wave locally.
  // Measure the wave using the eight-point groups it actually launches.
  const bool local_wave = prepared && !facts && product_group_count<8>(count) <= size;
  if (denominator_mode == 2 && groups >= 128 && !local_wave) {
    finish_forest(parallel::GridGroup{}, first, stop, failure, facts);
    return;
  }
  if (denominator_mode) {
    // The provisional seal consumes one exact failure bit for the range.
    if (local_wave) {
      // Spread adjacent groups as whole warps over the grid. Eight-point
      // products halve inversions while retaining coalesced field loads.
      finish_product<8, true>(product_wave_rank(rank), size, first, stop, failure, nullptr);
    } else {
      finish_product<4>(rank, size, first, stop, failure, facts);
    }
    return;
  }
  for(unsigned group=rank;group<groups;group+=size){
    r::fe prefix[4],z[4],total,inv;
    r::fe_1(total); bool need[4],nz[4];
    for(unsigned j=0;j<4;++j){
      const unsigned i=first+group+j*groups;need[j]=i<stop && active[i];
      r::fe_1(z[j]);r::fe_copy(prefix[j],total);
      if(need[j])for(unsigned k=0;k<10;++k)z[j][k]=xyz[2][k][i];
      nz[j]=r::fe_isnonzero(z[j]);if(!nz[j])r::fe_1(z[j]);
      r::fe_mul(total,total,z[j]);
    }
    if(!(need[0]||need[1]||need[2]||need[3]))continue;
    r::fe_invert(inv,total);
    for(int j=3;j>=0;--j){
      r::fe iz; r::fe_mul(iz,inv,prefix[j]);r::fe_mul(inv,inv,z[j]);
      if(!need[j])continue;
      if(!nz[j])r::fe_0(iz);
      const unsigned i=first+group+j*groups;
      r::fe x,y;for(unsigned k=0;k<10;++k){x[k]=xyz[0][k][i];y[k]=xyz[1][k][i];}
      r::fe_mul(x,x,iz);r::fe_mul(y,y,iz);
      uint8_t b[32];r::fe_tobytes(b,y);b[31]^=r::fe_isnegative(x)<<7;
      const bool valid=crypto::ed25519::crypto_verify_32(b,signature[i])==0;
      if (facts) facts[i].valid=valid;
      if (!valid) {
        if (failure) atomicOr(failure,1u);
        atomicAdd(&counts[3],1ULL);
      }
    }
  }
}
#if TC_ED25519_WIDE_BASE && TC_ED25519_RADIX_SEARCH
template<unsigned Bits, typename Table>
__device__ __noinline__ bool fixed_radix(const parallel::VerificationFact& fact, const auth::SessionTable& key,
    const auth::Parsed& parsed, auth::Scratch& scratch, const Table& table, unsigned slot) {
  if (slot < N) {
    r::ge_p2 point;
    const bool started = crypto::ed25519::fast::verify_fixed_radix<Bits>(
        fact.key, key, fact.wire().bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch.ed, table, &point);
    if (started) save(slot, point, parsed.signature);
    return started;
  }
  return crypto::ed25519::fast::verify_fixed_radix<Bits>(
      fact.key, key, fact.wire().bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch.ed, table);
}
template<unsigned Bits, typename Table>
__device__ __noinline__ bool fixed_radix_point(const parallel::VerificationFact& fact,
    const crypto::ed25519::ref10::ge_p3& neg_point,
    const auth::Parsed& parsed, auth::Scratch& scratch, const Table& table, unsigned slot) {
  if (slot < N) {
    r::ge_p2 point;
    const bool started = crypto::ed25519::fast::verify_fixed_radix_point<Bits>(
        fact.key, neg_point, fact.wire().bytes, parsed.signed_len, parsed.signature, parsed.signature_len,
        scratch.ed, table, &point);
    if (started) save(slot, point, parsed.signature);
    return started;
  }
  return crypto::ed25519::fast::verify_fixed_radix_point<Bits>(
      fact.key, neg_point, fact.wire().bytes, parsed.signed_len, parsed.signature, parsed.signature_len,
      scratch.ed, table);
}
#endif
extern "C" __global__ void tc_live_dense_group(unsigned val,unsigned long long* out){
  if(val<3){mode=val!=0;skip_memo=val==2;}
  out[0]=mode+skip_memo;for(unsigned i=0;i<4;++i)out[i+1]=counts[i];out[5]=recomputed;
}
}
#if TC_ED25519_JOINT_COMB
template<uint32_t R, uint32_t S, uint32_t H>
TC_FN uint32_t prepared_opening_slots(const auth::State<R,S,H>& parent) {
  const uint32_t count = parent.session_count;
  if (!tc_joint_enabled || !tc_key_radix8 ||
      !tc_private_key_workspace || tc_prepared_arithmetic != 2 ||
      tc_exec_fixed_radix != 10 || !count || count > JOINT_SESSIONS || count > S) return 0;
  const unsigned required = (1u << count) - 1;
  if ((joint_ready_mask() & required) != required || count > tc_joint_snapshot_count) return 0;
  for (uint32_t slot = 0; slot < count; ++slot) {
    const auto& session = parent.sessions[slot];
    const auto& generation = tc_opening_key_gen[slot];
    if (!session.active || session.id != generation.id || session.granted_at != generation.granted_at ||
        session.account != generation.account ||
        !crypto::ed25519::fast::matches(session.key, 32, tc_joint_snapshot[slot])) return 0;
  }
  return count;
}
#endif
#if TC_CB_SPARSE_RETRY_FACTS
namespace retry_facts {
// Private to this sink's current tc_cb_exec job. The parent bank and sealed input
// span stay owned through both walks. A different job always starts disarmed.
struct Answer { uint32_t opening_slot; bool valid; };
__device__ Answer answers[dense::N];
__device__ bool enabled, ready;
__device__ unsigned long long ranges, positive, negative;
extern "C" __global__ void tc_live_retry_facts(uint32_t mode, unsigned long long* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode <= 1 && !tc_cb_replay) enabled = mode != 0;
  out[0] = enabled; out[1] = ranges; out[2] = positive; out[3] = negative;
}
} // namespace retry_facts
#endif
// The node's facts (parallel::preverify's), the signature taken from the note of intake's own check where the key
// is the one intake used; otherwise verified here (the verify-once memo first, as preverify).
template<uint32_t R, uint32_t S, uint32_t H>
__device__ __noinline__ bool exec_verify_session_fact(const auth::State<R,S,H>& parent,
        const parallel::VerificationFact& f, auth::Scratch& scratch, uint32_t v, uint64_t position,
        unsigned slot = dense::N) {
#if TC_CB_INGRESS_AUTH
  const uint32_t ingress_answer = ingress_auth::answer(position, f);
  if (ingress_answer) { CBX_N(0, 1); return ingress_answer == 2; }
#endif
#if TC_CB_TERM_ACK_LOOKAHEAD
  const uint32_t projected = ack_lookahead::answer(position, f);
  if (projected) { CBX_N(0, 1); return projected == 2; }
#endif
  const auto* note = note_at(v, position);
  if (note && note->verified && equal(note->key, f.key, 32)) { CBX_N(0, 1); return true; }
  const auto& wire = f.wire();
  auto& p = scratch.parsed;
#if TC_CB_FROZEN_TRADE_FACTS && TC_CB_FROZEN_TRADE_PROJECTION
  if (f.profile == 2 && f.session_pad == parallel::VerificationFact::FROZEN) {
    // Every signature consumer below reads only these three parsed fields.
    // Its challenge and group equation still read the original signed frame.
    p.signed_len = auth::HEADER_BYTES + sizeof(TxVector);
    p.signature = wire.bytes + p.signed_len + 2;
    p.signature_len = 64;
  } else
#endif
    auth::parse(wire.bytes, wire.length, p);
#if TC_VERIFY_ONCE
  if (exec_memo_may_hit) {
  uint8_t d[32]; parallel::vonce_digest(f.key, 32, wire.bytes, p.signed_len, p.signature, p.signature_len, d);
#if TC_CB_EXEC_AHEAD_AUTH
  const uint32_t ahead = ahead_auth::answer(position, d);
  if (ahead) { CBX_N(0, 1); return ahead == 2; }
#endif
  if (parallel::vonce_known(d)) { CBX_N(0, 1); return true; }
  }
#endif
  CBX_N(1, 1);
#if TC_ED25519_JOINT_COMB && !TC_CB_LAZY_KEY_TABLES
  static_assert(auth::SESSION_TABLE == 2);
  if (tc_joint_enabled && f.session < S && f.session < JOINT_SESSIONS &&
      (joint_ready_mask() & (1u << f.session))) {
    const auto& table = tc_joint_snapshot[f.session];
    if (tc_key_radix8 && tc_exec_fixed_radix==10 && equal(f.key,table.key,32)) {
      // Count one warp at a time without changing any validation decision.
      const unsigned mask=__activemask();
      if ((threadIdx.x%32)==unsigned(__ffs(mask)-1))
        atomicAdd(reinterpret_cast<unsigned long long*>(&tc_key_radix_hits),static_cast<unsigned long long>(__popc(mask)));
      if (tc_private_key_workspace) {
        struct {
          crypto::ed25519::Hash512 hash;
          uint8_t digest[64], encoded[32];
        } local;
        if (tc_prepared_arithmetic == 2) {
          crypto::ed25519::ref10::ge_p2 point;
          const bool grouped = slot < dense::N;
          const bool ok = crypto::ed25519::fast::verify_key_radix8<10,2>(f.key, table, wire.bytes, p.signed_len,
              p.signature, p.signature_len, local, crypto::ed25519::fast::RADIX_10_ROWS,
              &tc_wide_key_rows[f.session][0][0], grouped ? &point : nullptr);
          if (grouped && ok) dense::save(slot, point, p.signature);
          return ok;
        }
        if (tc_prepared_arithmetic == 1)
          return crypto::ed25519::fast::verify_key_radix8<10,1>(f.key, table, wire.bytes, p.signed_len,
              p.signature, p.signature_len, local, crypto::ed25519::fast::RADIX_10_ROWS,
              &tc_wide_key_rows[f.session][0][0]);
        return crypto::ed25519::fast::verify_key_radix8<10>(f.key, table, wire.bytes, p.signed_len,
            p.signature, p.signature_len, local, crypto::ed25519::fast::RADIX_10_ROWS,
            &tc_wide_key_rows[f.session][0][0]);
      }
      return crypto::ed25519::fast::verify_key_radix8<10>(f.key,table,wire.bytes,p.signed_len,
          p.signature,p.signature_len,scratch.ed,crypto::ed25519::fast::RADIX_10_ROWS,&tc_wide_key_rows[f.session][0][0]);
    }
    if (!tc_key_radix8 && equal(f.key, table.key, 32))
      return joint_ed::verify(wire.bytes, p.signed_len, p.signature, p.signature_len,
          table, &tc_joint_rows[f.session][0][0], scratch.ed);
  }
#endif
#if TC_CB_LAZY_KEY_TABLES
  const auto* table = f.session < S ? auth::lazy_table_if_hot(f.session, f.key) : f.grant_table;
  const auto* neg_pt = (!table && f.session < S) ? auth::lazy_point_if_ready(f.session, f.key) : nullptr;
#if TC_ED25519_WIDE_BASE && TC_ED25519_RADIX_SEARCH
  if (table && tc_exec_fixed_radix == 10)
    return dense::fixed_radix<10>(f, *table, p, scratch, crypto::ed25519::fast::RADIX_10_ROWS, slot);
  if (neg_pt && tc_exec_fixed_radix == 10)
    return dense::fixed_radix_point<10>(f, *neg_pt, p, scratch, crypto::ed25519::fast::RADIX_10_ROWS, slot);
  if (table && tc_exec_fixed_radix == 8)
    return dense::fixed_radix<8>(f, *table, p, scratch, crypto::ed25519::fast::RADIX_8_ROWS, slot);
  if (neg_pt && tc_exec_fixed_radix == 8)
    return dense::fixed_radix_point<8>(f, *neg_pt, p, scratch, crypto::ed25519::fast::RADIX_8_ROWS, slot);
#endif
  auth::ScalarVerification scalar;
  return scalar.verify(false, f.key, wire.bytes, wire.length, p, scratch, table);
#else
  const auto* table = f.session < S ? &parent.sessions[f.session].table : f.grant_table;
#if TC_ED25519_WIDE_BASE
#if TC_ED25519_RADIX_SEARCH
  if (table && tc_exec_fixed_radix == 8)
    return dense::fixed_radix<8>(f, *table, p, scratch,
                                  crypto::ed25519::fast::RADIX_8_ROWS, slot);
  if (table && tc_exec_fixed_radix == 10)
    return dense::fixed_radix<10>(f, *table, p, scratch,
                                   crypto::ed25519::fast::RADIX_10_ROWS, slot);
#endif
  if (tc_exec_wide_base && table)
    return crypto::ed25519::fast::verify_prepared_wide_base<auth::SESSION_TABLE>(
        f.key, 32, *table, wire.bytes, p.signed_len, p.signature,
        p.signature_len, scratch.ed);
#endif
  auth::ScalarVerification scalar;
  return scalar.verify(false, f.key, wire.bytes, wire.length, p, scratch, table);
#endif
}
#if TC_CB_TEST_AUTH_ROOT
__device__ uint32_t tc_auth_root_test_mode;
#endif
// Each full warp shares the exact original frame and genesis key.
__device__ __noinline__ bool exec_falcon_fact(const parallel::VerificationFact& fact,
                                              crypto::falcon::VerifyScratch& scratch) {
  const auto& wire = fact.wire();
  auth::Parsed p;
  if (!auth::parse(wire.bytes, wire.length, p)) return false;
  const uint32_t lane = threadIdx.x % 32;
#if TC_VERIFY_ONCE
  if (exec_memo_may_hit) {
    uint8_t digest[32];
    parallel::vonce_digest(fact.key, crypto::falcon::PUBLIC_BYTES, wire.bytes, p.signed_len,
                           p.signature, p.signature_len, digest);
    if (__shfl_sync(0xffffffffu, parallel::vonce_known(digest) ? 1 : 0, 0)) {
      if (!lane) CBX_N(0, 1);
      return true;
    }
  }
#endif
  const bool valid = parallel::falcon_verify_warp(fact.key, crypto::falcon::PUBLIC_BYTES,
      wire.bytes, p.signed_len, p.signature, p.signature_len, scratch);
  if (!lane) CBX_N(2, 1);
  return valid && p.signature[1] == 0;
}

#if TC_CB_DEFER_GRANT_PROOF
template<class W, class Index>
__device__ __noinline__ void exec_deferred_grant_proof(W* work, Index& index, uint32_t task) {
  const uint32_t grant = task / 2;
  if (task % 2 == 0) {
    index.prepare_deferred_warp(grant, work->scratch);
    return;
  }
  const uint32_t lane = threadIdx.x % 32;
  bool owner = false;
  if (!lane) {
    uint32_t idle = 0;
    owner = typename Index::TableSignal(index.deferred_falcon[grant]).compare_exchange_strong(
        idle, Index::BUILDING, cuda::memory_order_acq_rel);
  }
  if (!__shfl_sync(0xffffffffu, unsigned(owner), 0)) return;
  const uint32_t event = index.grant_event[grant];
  // Falcon owns only the Falcon field; the table warp owns the other key
  // scratch fields for this grant. Neither modifies the bound fact.
  const auto& fact = work->facts[event];
#if TC_CB_SLIM_LIVE_SINK
  auto& verifier = index.falcon_verify_scratch[grant];
#else
  auto& verifier = work->scratch[event].falcon;
#endif
  const bool valid = fact.profile == 1 && exec_falcon_fact(fact, verifier);
  if (!lane) typename Index::TableSignal(index.deferred_falcon[grant]).store(
      valid ? Index::PROVED : Index::REJECTED, cuda::memory_order_release);
}
#endif

#if TC_CB_DEFER_GRANT_PROOF
// Admission names the exact earlier grant selected at this event. The
// helper acquires that event's table and verifies the bound key again.
template<class W, class Index>
__device__ __forceinline__ const auth::SessionTable* pending_trade_table(
    const W* work, Index& index, uint32_t ordinal, uint32_t opening, uint32_t closing) {
  const uint32_t slot = work->admit.key[ordinal];
  if (slot < opening || slot >= closing) return nullptr;
  const uint32_t event = work->admit.sorted_grants[slot - opening];
  for (uint32_t j = 0; j < index.table_count; ++j) {
    if (index.grant_event[j] != event) continue;
    const auto* table = index.deferred_table(index.source, j, event);
    if (table && crypto::ed25519::fast::matches(work->facts[ordinal].key, 32, *table)) return table;
    break;
  }
  return nullptr;
}
#endif

