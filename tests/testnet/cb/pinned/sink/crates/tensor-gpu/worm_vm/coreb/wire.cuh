#pragma once
// Request kinds 19-21 on Core B's authenticated request format (coreb/wire.rs).
#include "common.cuh"

namespace tc_worm::coreb {

// Domains are literals at each use (a host pointer constant is not usable on the device).
#define TC_COREB_AUTH_DOMAIN "amoeba/tensor/auth/v1"
#define TC_COREB_REQUEST_DOMAIN "amoeba/tensor/request/v1"

WORM_FN uint32_t part_count(uint32_t len) { return (len + PART_PAYLOAD_BYTES - 1) / PART_PAYLOAD_BYTES; }

// object_limit: the logical length range an object type can declare; false: unknown type.
WORM_FN bool object_limit(uint32_t object, uint32_t &lo, uint32_t &hi) {
    if (object == OBJECT_IMAGE) {
        lo = WORM_HEADER_BYTES + 8;
        hi = WORM_HEADER_BYTES + MAX_PAYLOAD;
        return true;
    }
    if (object == OBJECT_WEIGHTS) {
        lo = 32;
        hi = 32 + MAX_PAYLOAD - 8;
        return true;
    }
    return false;
}

// request_id(signed) = sha256(pad32("amoeba/tensor/request/v1") || signed).
WORM_FN void request_id(const uint8_t *signed_bytes, uint32_t n, uint8_t out[32]) {
    HashSink s;
    sha_begin(s.sha);
    s.len = 0;
    put_pad32(s, TC_COREB_REQUEST_DOMAIN);
    s.add(signed_bytes, n);
    hash_end(s, out);
}

// A parsed upload part; chain, link and payload point into the request bytes.
struct PartView {
    uint8_t id[32];
    const uint8_t *chain, *next, *payload;
    uint32_t market, account, index, object, total_len;
};
WORM_FN uint32_t part_used(uint32_t total_len, uint32_t index) {
    const uint32_t rest = total_len - index * PART_PAYLOAD_BYTES;
    return rest < PART_PAYLOAD_BYTES ? rest : PART_PAYLOAD_BYTES;
}

// parse_part: 0, or the malformed code. Order of checks exactly as wire.rs.
WORM_FN uint8_t parse_part(const uint8_t *b, uint32_t length, PartView &p) {
    if (length != PART_REQUEST_BYTES)
        return M_LENGTH;
    if (!is_pad32(b, TC_COREB_AUTH_DOMAIN))
        return M_DOMAIN;
    const uint32_t kind = rd32(b + 64);
    const uint64_t nonce = rd64(b + 80), session = rd64(b + 88);
    if (kind != KIND_UPLOAD_PART)
        return M_KIND;
    if (rd32(b + 96) != PART_BODY_BYTES)
        return M_BODY_LENGTH;
    if (!bytes_zero(b + 76, 4) || !bytes_zero(b + 100, 4))
        return M_R_COMMIT;
    if (b[HEADER_BYTES + PART_BODY_BYTES] != 0 || b[HEADER_BYTES + PART_BODY_BYTES + 1] != 0)
        return M_SIGNATURE;
    const uint32_t total_len = uint32_t(session);
    const uint32_t object = uint32_t(session >> 32);
    uint32_t lo, hi;
    if (!object_limit(object, lo, hi) || total_len < lo || total_len > hi)
        return M_OBJECT;
    if (nonce >= uint64_t(part_count(total_len)))
        return M_PART_INDEX;
    const uint8_t *body = b + HEADER_BYTES;
    p.chain = b + 32;
    p.market = rd32(b + 68);
    p.account = rd32(b + 72);
    p.index = uint32_t(nonce);
    p.object = object;
    p.total_len = total_len;
    p.next = body;
    p.payload = body + PART_LINK_BYTES;
    request_id(b, HEADER_BYTES + PART_BODY_BYTES, p.id);
    const bool last = p.index + 1 == part_count(total_len);
    if (last != bytes_zero(p.next, 32))
        return M_PART_LINK;
    const uint32_t used = part_used(total_len, p.index);
    if (!bytes_zero(p.payload + used, PART_PAYLOAD_BYTES - used))
        return M_PART_PADDING;
    return 0;
}

// WORM_REGISTER's body: false on nonzero padding (Register::from_bytes).
WORM_FN bool parse_register(const uint8_t body[64], const uint8_t *&head, uint32_t &sub_account) {
    if (!bytes_zero(body + 36, 28))
        return false;
    head = body;
    sub_account = rd32(body + 32);
    return true;
}

enum : uint8_t { OP_PAUSE = 0, OP_RESUME, OP_UPDATE_WEIGHTS, OP_UPDATE_LIMITS, OP_STAKE_DELTA };
// The owner-level ops (worm_id 0; docs/worm.md): ALLOCATE and DEALLOCATE a trading
// sub-account (the sub-account's root), FUNDS_OUT available AMBA back to Solana (its owner's root).
enum : uint8_t { OP_ALLOCATE = 5, OP_DEALLOCATE = 6, OP_FUNDS_OUT = 7 };
// RETIRE (a worm's op, its owner's root): a stopped worm (stake 0, inactive, no orders) leaves the registry and its
// sub-account is free again.
enum : uint8_t { OP_RETIRE = 8 };
WORM_FN bool owner_level(uint8_t op) { return op >= OP_ALLOCATE && op <= OP_FUNDS_OUT; }
enum : uint8_t { AUTH_HOT = 0, AUTH_ROOT = 1 };
struct Control {
    uint8_t authority, op;
    uint64_t worm_id;
    const uint8_t *head; // UPDATE_WEIGHTS
    uint64_t max_position_notional;
    uint16_t max_drawdown_bps;
    uint64_t magnitude; // STAKE_DELTA's, FUNDS_OUT's amount (> 0)
    bool withdraw;
    uint32_t owner;              // ALLOCATE
    uint64_t after;              // FUNDS_OUT: the owner's sent once it applies
    const uint8_t *destination;  // FUNDS_OUT: the Solana destination (32 bytes)
};
// Control::from_bytes: 0, or the malformed code.
WORM_FN uint8_t parse_control(const uint8_t b[64], Control &c) {
    if (b[1] > 1)
        return M_MODE;
    c.authority = b[1];
    if (!bytes_zero(b + 2, 6))
        return M_PADDING;
    const uint8_t *arg = b + 16;
    uint32_t used;
    c.head = nullptr;
    c.max_position_notional = 0;
    c.max_drawdown_bps = 0;
    c.magnitude = 0;
    c.withdraw = false;
    c.owner = 0;
    c.after = 0;
    c.destination = nullptr;
    switch (b[0]) {
    case OP_PAUSE:
    case OP_RESUME:
        used = 0;
        break;
    case OP_UPDATE_WEIGHTS:
        c.head = arg;
        used = 32;
        break;
    case OP_UPDATE_LIMITS:
        c.max_position_notional = rd64(arg);
        c.max_drawdown_bps = rd16(arg + 8);
        used = 10;
        break;
    case OP_STAKE_DELTA:
        if (arg[8] > 1)
            return M_OPERATION;
        c.magnitude = rd64(arg);
        c.withdraw = arg[8] == 1;
        used = 9;
        break;
    case OP_ALLOCATE:
        c.owner = rd32(arg);
        used = 4;
        break;
    case OP_DEALLOCATE:
        used = 0;
        break;
    case OP_FUNDS_OUT:
        c.magnitude = rd64(arg);
        c.after = rd64(arg + 8);
        c.destination = arg + 16;
        if (c.magnitude == 0)
            return M_OPERATION;
        used = 48;
        break;
    case OP_RETIRE:
        used = 0;
        break;
    default:
        return M_OPERATION;
    }
    c.op = b[0];
    if (!bytes_zero(arg + used, 48 - used))
        return M_PADDING;
    // A hot session can stop trading; everything else needs the root.
    if (c.authority == AUTH_HOT && c.op != OP_PAUSE)
        return M_MODE;
    c.worm_id = rd64(b + 8);
    // An owner-level op names no worm.
    if (owner_level(c.op) && c.worm_id != 0)
        return M_OPERATION;
    return 0;
}

} // namespace tc_worm::coreb
