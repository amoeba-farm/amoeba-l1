// Included inside body_pack, after the fixed layout codec.
__device__ bool mixed_interior;
#if TC_CB_TERM_ARRIVAL_INTERIOR
__device__ bool arrival_interior;
__device__ uint64_t arrival_pair_tx[N], arrival_pair_fast, arrival_pair_scalar;
TC_FN bool arrival_codec(uint32_t k) { return arrival_interior && arrival::mixed(k); }
#else
TC_FN bool arrival_codec(uint32_t) { return false; }
#endif
TC_CONST uint8_t INTERIOR_TAG[16] = "TC/binterior/v1";
constexpr uint32_t INTERIOR_MARK = 3;
constexpr uint32_t INTERIOR_PAYLOAD = 2 + PAIR / STRIDE * RETAINED + PAIR % STRIDE;
static_assert(INTERIOR_PAYLOAD < FRAME && STRIDE <= 256);

TC_FN uint32_t projected_field(uint32_t p) {
  return p / STRIDE * RETAINED + before(p % STRIDE,76,80) + before(p % STRIDE,84,100) +
         before(p % STRIDE,109,111) + before(p % STRIDE,116,128) +
         before(p % STRIDE,132,148) + before(p % STRIDE,174,238);
}

TC_FN uint32_t interior_length(uint32_t phase) {
  return 2 + projected_field(phase + PAIR) - projected_field(phase);
}

// Called on a completed, immutable original-order body. The phase is only a compression hint.
// Every omitted literal is checked separately against the actual body bytes.
TC_FN uint32_t interior_phase(const uint8_t* body, uint32_t count, uint32_t begin) {
  if (begin < batch::BODY_HEAD + 8 * count || !count) return STRIDE;
  uint32_t lo = 0, hi = count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi-lo)/2;
    if (auth::read32(body + batch::BODY_HEAD + mid*4) <= begin) lo=mid+1;
    else hi=mid;
  }
  if (!lo) return STRIDE;
  const uint32_t row=auth::read32(body + batch::BODY_HEAD + 4*(lo-1));
  return begin-row < STRIDE ? begin-row : STRIDE;
}

TC_FN bool interior_fits(const uint8_t* source, uint32_t phase, uint32_t lane) {
  if (phase >= STRIDE) return false;
  const Layout one{1, batch::BODY_HEAD + 8 + STRIDE};
  bool same=true;
  for (uint32_t i=lane; i<PAIR; i+=32) {
    const uint32_t field=(phase+i)%STRIDE;
    if (position(field)<0) same &= source[i]==one.expected(one.head()+field);
  }
  return __all_sync(0xffffffffu,same);
}

TC_FN void interior_pack(const uint8_t* source, uint32_t phase, uint8_t* out, uint32_t lane) {
  if (!lane) { out[0]=INTERIOR_MARK; out[1]=uint8_t(phase); }
  const uint32_t base=projected_field(phase);
  for (uint32_t i=lane; i<PAIR; i+=32) {
    const uint32_t p=phase+i;
    const int32_t kept=position(p%STRIDE);
    if (kept>=0) out[2+(p/STRIDE)*RETAINED+uint32_t(kept)-base]=source[i];
  }
  for (uint32_t i=interior_length(phase)+lane; i<INTERIOR_PAYLOAD; i+=32) out[i]=0;
}

TC_FN void interior_unpack(const uint8_t* in, uint8_t* out, uint32_t lane, uint32_t lanes) {
  const uint32_t phase=in[1], base=projected_field(phase);
  const Layout one{1, batch::BODY_HEAD + 8 + STRIDE};
  for (uint32_t i=lane; i<PAIR; i+=lanes) {
    const uint32_t p=phase+i, field=p%STRIDE;
    const int32_t kept=position(field);
    out[i]=kept<0 ? one.expected(one.head()+field) : in[2+p/STRIDE*RETAINED+uint32_t(kept)-base];
  }
}

TC_FN bool interior_decode(transport::Frame& frame, uint32_t length, Layout layout, uint32_t index, Part& piece) {
  if (!(mixed_interior
#if TC_CB_TERM_ARRIVAL_INTERIOR
        || arrival_interior
#endif
        ) || length!=HEADER+INTERIOR_PAYLOAD || (index&1) ||
      uint64_t(index)*FRAME+PAIR>layout.total || auth::read32(frame.bytes+90)!=layout.total ||
      auth::read32(frame.bytes+94)!=index || !equal(frame.bytes+42,INTERIOR_TAG,16)) return false;
  const auto* in=frame.bytes+HEADER;
  if (in[0]!=INTERIOR_MARK || in[1]>=STRIDE) return false;
  piece={index*FRAME,PAIR,0,interior_length(in[1])};
  const uint8_t native[16]="TC/fragment/v1";
  restore_native_tag(frame,native);
  auth::write32(frame.bytes+90,INTERIOR_PAYLOAD);
  auth::write32(frame.bytes+94,0);
  transport::Fragment envelope{};
  return transport::decode(frame,length,1,live.who+1,envelope);
}
