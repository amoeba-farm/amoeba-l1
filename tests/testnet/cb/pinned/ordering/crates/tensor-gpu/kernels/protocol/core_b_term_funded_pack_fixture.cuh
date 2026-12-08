// Reversible wire projection for the fixed-layout external API body. A
// packet owns one or two consecutive native fragments. Bytes omitted from
// the wire must match the same public layout on the sender and receiver.
namespace body_pack {
constexpr uint32_t FRAME = transport::FRAGMENT_BYTES;
constexpr uint32_t PAIR = 2 * FRAME;
constexpr uint32_t HEADER = transport::FRAME_HEADER + transport::HEADER_BYTES;
constexpr uint32_t STRIDE = api_source::STRIDE;
constexpr uint32_t RETAINED = 114;
constexpr uint8_t VERSION = 1, PADDED_VERSION = 2;
constexpr uint32_t MAX_PAYLOAD = 1 + PAIR / STRIDE * RETAINED + PAIR % STRIDE;
static_assert(STRIDE==238 && FRAME==batch::WIRE_FRAME && MAX_PAYLOAD<=FRAME);
TC_CONST uint8_t TAG[16] = "TC/bpack/v1";
TC_CONST uint8_t AUTH_DOMAIN[32] = "amoeba/tensor/auth/v1";

__device__ bool enabled, vector_receive, pad_transmit;
__device__ uint64_t sent, received;
__device__ uint8_t restored[PAIR];  // Owner-only scratch for scalar allocation and completion.
__device__ uint32_t field_pairs[STRIDE/2];
__device__ uint8_t* transmit_cache;
__device__ uint64_t cache_bytes;
__device__ RangeArray<uint64_t> cache_offsets;

TC_FN bool fixed(uint32_t k) {
  return k<state.count && state.sizes[k]==batch::BODY_HEAD+(8+STRIDE)*state.counts[k];
}

TC_FN bool from_api(uint32_t k) { return fixed(k) && api_source::fixed_layout[k]; }

// Retain the independent fields, including both signed copies of account
// and nonce. No packed span refers to another span, even mid-request.
TC_FN int32_t position(uint32_t field) {
  if (field>=174) return field-124;                  // Signature.
  if (field>=132 && field<148) return field-98;       // Trade nonce and target.
  if (field>=116 && field<128) return field-94;       // Trade account, price and quantity.
  if (field>=109 && field<111) return field-89;       // Operation and side.
  if (field>=84 && field<100) return field-80;         // Authentication nonce and session.
  if (field>=76 && field<80) return field-76;          // Authentication account.
  return -1;
}

TC_FN uint32_t before(uint32_t field, uint32_t start, uint32_t end) {
  return min(max(field,start),end)-start;
}

struct Layout {
  uint32_t count, total;

  TC_FN uint32_t head() const { return batch::BODY_HEAD+8*count; }

  TC_FN uint32_t projected(uint32_t byte) const {
    if (byte<=head()) return 0;
    const uint32_t records=byte-head(), f=records%STRIDE;
    return records/STRIDE*RETAINED+before(f,76,80)+before(f,84,100)+before(f,109,111)+
           before(f,116,128)+before(f,132,148)+before(f,174,238);
  }

  TC_FN int32_t retained(uint32_t byte) const {
    if (byte<head()) return -1;
    const uint32_t record=byte-head();
    const int32_t field=position(record%STRIDE);
    return field<0 ? -1 : int32_t(record/STRIDE*RETAINED)+field;
  }

  TC_FN uint32_t table_word(uint32_t word) const {
    if (!word) return batch::BODY_KEPT;
    if (word==1) return count;
    const uint32_t slot=word-2;
    return slot<count ? head()+slot*STRIDE : slot-count;
  }

  TC_FN uint8_t expected(uint32_t byte) const {
    if (byte<head()) return table_word(byte/4)>>(8*(byte%4));
    const uint32_t field=(byte-head())%STRIDE;
    if (field<4) return api_source::TRADE_BYTES>>(8*field);
    if (field<36) return AUTH_DOMAIN[field-4];
    if (field<68) return members.genesis[field-36];
    if (field<72) return auth::TRADE>>(8*(field-68));
    if (field<76) return MARKET>>(8*(field-72));
    if (field==100 || field==172) return 64;
    if (field==108) return tc::VERSION;
    if (field>=112 && field<116) return MARKET>>(8*(field-112));
    return 0;
  }
};

#if TC_CB_TERM_API_GRID_RX
constexpr uint32_t KEPT_BYTE = 1u << 8;
__device__ bool ingress_tiles;
__device__ uint32_t ingress_word_map[api_source::TRADE_BYTES / 2];
__device__ RangeArray<uint8_t[api_source::api::RECORDS]> ingress_projection_ready;
__device__ RangeArray<uint32_t> ingress_projection_reused;

extern "C" __global__ void tc_term_funded_pack_ingress_tiles() {
  if (blockIdx.x) return;
  if (live.who || !api_source::grid_rx_enabled || !transmit_cache || api_source::accepted || live.published) {
    if (!threadIdx.x) live.error = 92;
    return;
  }
  static_assert(api_source::TRADE_BYTES % 2 == 0 && RETAINED % 2 == 0);
  const uint32_t word = threadIdx.x;
  if (word < api_source::TRADE_BYTES / 2) {
    const uint32_t field = 4 + 2 * word;
    const Layout one{1, batch::BODY_HEAD + 8 + STRIDE};
    uint32_t packed = 0;
    for (uint32_t byte = 0; byte < 2; ++byte) {
      const int32_t kept = position(field + byte);
      const uint32_t plan = kept < 0 ? one.expected(one.head() + field + byte) : KEPT_BYTE | uint32_t(kept);
      packed |= plan << (16 * byte);
    }
    ingress_word_map[word] = packed;
  }
  __syncthreads();
  if (!threadIdx.x && !live.error) ingress_tiles = true;
}

// Same load feeds the canonical record and its reusable packed projection.
// Only a complete immutable source row can contribute to checked fanout.
TC_FN void copy_ingress_projection(uint32_t k, uint32_t order, const uint16_t* source,
                                   uint16_t* body, uint32_t lane) {
  auto* cache = reinterpret_cast<uint16_t*>(transmit_cache + cache_offsets[k] + order * RETAINED);
  bool matches = true;
  for (uint32_t word = lane; word < api_source::TRADE_BYTES / 2; word += 32) {
    const auto value = __ldcg(source + word);
    body[word] = value;
    const uint32_t map = ingress_word_map[word];
    const uint32_t low = map & 0xffff, high = map >> 16;
    if (!((low | high) & KEPT_BYTE)) {
      matches &= value == (low | (high << 8));
    } else if ((low & KEPT_BYTE) && !(low & 1) && high == low + 1) {
      cache[(low & 0xff) / 2] = value;
    } else {
      // An unaligned interval can keep one byte of each neighboring word.
      auto* bytes = reinterpret_cast<uint8_t*>(cache);
      if (low & KEPT_BYTE) bytes[low & 0xff] = uint8_t(value);
      else matches &= uint8_t(value) == low;
      if (high & KEPT_BYTE) bytes[high & 0xff] = uint8_t(value >> 8);
      else matches &= uint8_t(value >> 8) == high;
    }
  }
  const bool exact = __all_sync(0xffffffffu, matches);
  if (!lane) ingress_projection_ready[k][order] = exact;
}
#endif

struct Part { uint32_t start, size, projected, length; };

TC_FN Part part(Layout layout, uint32_t index) {
  const uint32_t start=index*FRAME, size=min(PAIR,layout.total-start);
  const uint32_t projected=layout.projected(start);
  return {start,size,projected,1+layout.projected(start+size)-projected};
}

#if TC_CB_TERM_API_GRID_RX
TC_FN bool projected_ingress_pair(uint32_t k, Layout layout, Part piece, uint32_t lane) {
  if (!ingress_tiles) return false;
  const uint32_t head = layout.head();
  const uint32_t stop = piece.start + piece.size;
  if (stop <= head) return true;  // The fixed-layout constructor owns the table.
  const uint32_t first = (max(head, piece.start) - head) / STRIDE;
  const uint32_t last = (stop - 1 - head) / STRIDE;
  static_assert(PAIR / STRIDE + 2 <= 32);
  return __all_sync(0xffffffffu, first + lane > last || ingress_projection_ready[k][first + lane]);
}

extern "C" __global__ void tc_term_funded_pack_ingress_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  uint64_t reused = 0;
  for (uint32_t k = 0; k < range_ring::configured(state.count); ++k) reused += ingress_projection_reused[k];
  out[0] = ingress_tiles;
  out[1] = reused;
}
#endif

TC_FN uint32_t wire_payload(Part piece) { return pad_transmit ? MAX_PAYLOAD : piece.length; }
TC_FN uint8_t marker() { return pad_transmit ? PADDED_VERSION : VERSION; }

template<bool Cache>
TC_FN bool fits(Layout layout, Part piece, const uint8_t* source, uint8_t* cache, uint32_t lane) {
  bool same=true;
  for (uint32_t i=lane; i<piece.size; i+=32) {
    const uint32_t at=piece.start+i;
    const int32_t retained=layout.retained(at);
    if (retained<0) same &= source[at]==layout.expected(at);
    else if constexpr (Cache) cache[retained]=source[at];
  }
  return __all_sync(0xffffffffu,same);
}

TC_FN void copy_packed(Layout layout, Part piece, const uint8_t* source, uint8_t* output, uint32_t lane) {
  if (!lane) output[0]=marker();
  for (uint32_t i=lane; i<piece.size; i+=32) {
    const uint32_t at=piece.start+i;
    const int32_t retained=layout.retained(at);
    if (retained>=0) output[1+uint32_t(retained)-piece.projected]=source[at];
  }
}

TC_FN void copy_cached(Part piece, const uint8_t* cache, uint8_t* output, uint32_t lane) {
  if (!lane) output[0]=marker();
  for (uint32_t i=lane; i<piece.length-1; i+=32)
    output[1+i]=cache[piece.projected+i];
}

TC_FN void unpack(Layout layout, Part piece, const uint8_t* input, uint8_t* output, uint32_t lane, uint32_t lanes) {
  for (uint32_t i=lane; i<piece.size; i+=lanes) {
    const uint32_t at=piece.start+i;
    const int32_t retained=layout.retained(at);
    output[i]=retained<0 ? layout.expected(at) : input[1+uint32_t(retained)-piece.projected];
  }
}

constexpr uint32_t LITERAL = 256, SELECTOR_BITS = 9;

TC_FN uint32_t selector(uint32_t field, Layout layout) {
  const int32_t kept=position(field);
  return kept<0 ? LITERAL | layout.expected(layout.head()+field) : uint32_t(kept);
}

TC_FN uint8_t select_byte(uint32_t select, const uint8_t* input, int32_t base) {
  return select<LITERAL ? input[base+int32_t(select)] : uint8_t(select);
}

// The native pair starts on a word boundary and signed records have even
// byte lengths. Advance by one warp's worth of halfwords without dividing
// by STRIDE or testing six field intervals for every output byte.
TC_FN void unpack_vector(Layout layout, Part piece, const uint8_t* input, uint8_t* output, uint32_t lane) {
  static_assert(FRAME%4==0 && batch::BODY_HEAD%4==0 && STRIDE%2==0);
  static_assert(offsetof(batch::Entry,body)%alignof(uint32_t)==0);
  const uint32_t end=piece.start+piece.size, head=layout.head();
  const uint32_t table_end=min(head,end);
  for (uint32_t at=piece.start+4*lane; at<table_end; at+=128)
    reinterpret_cast<uint32_t*>(output)[(at-piece.start)/4]=layout.table_word(at/4);

  uint32_t at=max(head,piece.start)+2*lane;
  const uint32_t relative=at-head;
  uint32_t field=relative%STRIDE;
  int32_t base=int32_t(relative/STRIDE*RETAINED)-int32_t(piece.projected)+1;
  for (; at<end; at+=64) {
    const uint32_t select=__ldg(field_pairs+field/2);
    const uint16_t lo=select_byte(select&((1u<<SELECTOR_BITS)-1),input,base);
    const uint16_t hi=select_byte(select>>SELECTOR_BITS,input,base);
    reinterpret_cast<uint16_t*>(output)[(at-piece.start)/2]=lo|(hi<<8);
    field+=64;
    if (field>=STRIDE) { field-=STRIDE; base+=RETAINED; }
  }
}

TC_FN void restore_native_tag(transport::Frame& frame, const uint8_t* tag) {
  for (uint32_t i=0; i<16; ++i) frame.bytes[42+i]=tag[i];
}

TC_FN bool decode(transport::Frame& frame, uint32_t length, Layout layout, uint32_t index, Part& piece) {
  if (length<=HEADER || length>HEADER+MAX_PAYLOAD || index%2 || index>=transport::count(layout.total) ||
      auth::read32(frame.bytes+90)!=layout.total || auth::read32(frame.bytes+94)!=index ||
      !equal(frame.bytes+42,TAG,16)) return false;
  piece=part(layout,index);
  const uint32_t payload=length-HEADER;
  const uint8_t version=frame.bytes[HEADER];
  const bool ordinary=version==VERSION && payload==piece.length;
  const bool padded=version==PADDED_VERSION && payload==MAX_PAYLOAD && payload<piece.size && piece.length<=payload;
  if (!ordinary && !padded) return false;
  // Validate the unchanged virtual IP/UDP envelope against its actual length.
  // Only the scratch frame is normalized for the original decoder.
  const uint8_t native[16]="TC/fragment/v1";
  restore_native_tag(frame,native);
  auth::write32(frame.bytes+90,payload);
  auth::write32(frame.bytes+94,0);
  transport::Fragment envelope{};
  return transport::decode(frame,length,1,live.who+1,envelope);
}

TC_FN bool zero_padding(const transport::Frame& frame, Part piece, uint32_t length, uint32_t lane, uint32_t lanes) {
  bool zero=true;
  for (uint32_t i=HEADER+piece.length+lane; i<length; i+=lanes) zero &= frame.bytes[i]==0;
  return zero;
}

#include "core_b_mixed_interior_fixture.cuh"
#include "core_b_packed_duplicate_fixture.cuh"

TC_FN void place_native(transport::Frame& frame, uint32_t k, uint32_t index, Part piece, bool interior=false, uint32_t provisional=0) {
  const Layout layout{state.counts[k],provisional ? provisional : state.sizes[k]};
  if (interior) interior_unpack(frame.bytes+HEADER,restored,0,1);
  else unpack(layout,piece,frame.bytes+HEADER,restored,0,1);
  for (uint32_t offset=0; offset<piece.size; offset+=FRAME) {
    uint32_t n=0;
    transport::encode_header(frame,layout.total,body_id(k),index+offset/FRAME,1,live.who+1,n);
    net::wide_copy(frame.bytes+HEADER,restored+offset,n-HEADER);
    batch::frame_take(live.who,0,frame.bytes,n,&lookup);
  }
}
} // namespace body_pack

extern "C" __global__ void tc_term_funded_packed_fanout() {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who>=N || state.taken || live.published || !state.coalesced_rx ||
      (!live.who && (!api_source::early_fanout || !state.local_delivery))) {
    live.error=79;
    return;
  }
  body_pack::enabled=true;
}

extern "C" __global__ void tc_term_funded_mixed_interior() {
  if (!blockIdx.x && !threadIdx.x && !live.published && body_pack::enabled) body_pack::mixed_interior=true;
}

extern "C" __global__ void tc_term_funded_packed_duplicate_mode(uint32_t mode, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (mode<=1 && live.who && live.who<N && body_pack::enabled && !state.taken)
    body_pack::packed_duplicate_bypass=bool(mode);
  out[0]=body_pack::packed_duplicate_bypass;
  out[1]=body_pack::duplicate_datagrams;
  out[2]=body_pack::duplicate_halves;
  out[3]=body_pack::duplicate_complete;
}
extern "C" __global__ void tc_term_funded_packed_frames(uint64_t* out) {
  if (!blockIdx.x && !threadIdx.x) { out[0]=body_pack::sent; out[1]=body_pack::received; }
}

extern "C" __global__ void tc_term_funded_packed_rx_vector() {
  if (blockIdx.x || threadIdx.x) return;
  if (!live.who || live.who>=N || !body_pack::enabled || !warp_body_receive || state.taken) {
    live.error=80;
    return;
  }
  const body_pack::Layout record{1,batch::BODY_HEAD+8+body_pack::STRIDE};
  for (uint32_t i=0; i<body_pack::STRIDE; i+=2) {
    body_pack::field_pairs[i/2]=body_pack::selector(i,record) |
                               (body_pack::selector(i+1,record)<<body_pack::SELECTOR_BITS);
  }
  body_pack::vector_receive=true;
}

extern "C" __global__ void tc_term_funded_packed_tx_cache_size(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !body_pack::enabled || state.taken || body_pack::transmit_cache) {
    live.error=81;
    return;
  }
  uint64_t bytes=0;
  for (uint32_t k=0; k<range_ring::configured(state.count); ++k) {
    if (!body_pack::from_api(k)) continue;
    body_pack::cache_offsets[k]=bytes;
    bytes+=uint64_t(state.counts[k])*body_pack::RETAINED;
  }
  *out=body_pack::cache_bytes=bytes;
}

extern "C" __global__ void tc_term_funded_packed_tx_cache_attach(uint8_t* cache, uint64_t bytes) {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !body_pack::enabled || state.taken || body_pack::transmit_cache ||
      !cache || !bytes || bytes!=body_pack::cache_bytes) {
    live.error=81;
    return;
  }
  body_pack::transmit_cache=cache;
}

extern "C" __global__ void tc_term_funded_packed_pad_tx() {
  if (blockIdx.x || threadIdx.x) return;
  if (live.who || !body_pack::enabled || state.taken || live.published) {
    live.error=82;
    return;
  }
  body_pack::pad_transmit=true;
}
