#!/usr/bin/env python3
"""Build the SLH-DSA-SHA2-128s GPU known answers from NIST ACVP JSON.

Source: https://github.com/usnistgov/ACVP-Server, commit
c719d09ba78c58c8a2083f0967c23fafb2e088bc (tag RELEASE/v1.1.0.44, committed
2026-12-01, downloaded 2026-12-06), the sample vector sets
  gen-val/json-files/SLH-DSA-sigVer-FIPS205/internalProjection.json
  gen-val/json-files/SLH-DSA-sigGen-FIPS205/internalProjection.json
from https://raw.githubusercontent.com/usnistgov/ACVP-Server/<commit>/<path>.
Put each download in its own new, empty directory (untrusted data) and run
this script with python3 -I. The SHA-256 of both files is pinned below.

The vectors come from NIST, never from the implementation under test.
sigVer cases carry NIST's verdict (testPassed) and its reason; sigGen cases are
NIST's own signatures, so each must verify. The selection is pinned by tcId:
for SLH-DSA-SHA2-128s, every valid sigVer case (2 internal, 2 external with a
non-empty context), one failing sigVer case per reason and interface (the one
with the shortest message), and seven sigGen signatures (deterministic and
hedged, internal and external, contexts of 0, 53, 67 and 255 bytes).
Pre-hash (HashSLH-DSA) groups are not used: the verifier does not provide it.

Usage: slh_dsa_vectors.py SIGVER_JSON SIGGEN_JSON [--check]
"""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT = "c719d09ba78c58c8a2083f0967c23fafb2e088bc"
HASHES = {
    "sigVer": "fc63f0985992bad1e68d24a74b3eec2b82199b4a94b06ba7195b61c44ec092d0",
    "sigGen": "88ebee9d9aa95a38cd4ecf6c0bb63668782c3af9a931acbcd6364f86e6693347",
}
PARAMETER_SET = "SLH-DSA-SHA2-128s"
SIGNATURE_BYTES = 7856
VALID = "valid signature and message - signature should verify successfully"
# (file, tcId, interface, verdict, NIST's reason for sigVer; None for sigGen).
SELECTED = [
    ("sigVer", 427, "internal", True, VALID),
    ("sigVer", 428, "internal", True, VALID),
    ("sigVer", 258, "external", True, VALID),
    ("sigVer", 263, "external", True, VALID),
    ("sigVer", 431, "internal", False, "invalid signature - too small"),
    ("sigVer", 422, "internal", False, "invalid signature - too large"),
    ("sigVer", 432, "internal", False, "modified signature - R"),
    ("sigVer", 425, "internal", False, "modified signature - SIGFORS"),
    ("sigVer", 421, "internal", False, "modified signature - SIGHT"),
    ("sigVer", 433, "internal", False, "modified message"),
    ("sigVer", 257, "external", False, "invalid signature - too small"),
    ("sigVer", 260, "external", False, "invalid signature - too large"),
    ("sigVer", 262, "external", False, "modified signature - R"),
    ("sigVer", 266, "external", False, "modified signature - SIGFORS"),
    ("sigVer", 254, "external", False, "modified signature - SIGHT"),
    ("sigVer", 256, "external", False, "modified message"),
    ("sigGen", 271, "internal", True, None),  # deterministic
    ("sigGen", 275, "internal", True, None),  # deterministic
    ("sigGen", 583, "internal", True, None),  # hedged
    ("sigGen", 159, "external", True, None),  # deterministic, empty context
    ("sigGen", 160, "external", True, None),  # deterministic
    ("sigGen", 474, "external", True, None),  # hedged
    ("sigGen", 469, "external", True, None),  # hedged, 255-byte context
]
SOURCE = {"sigVer": 0, "sigGen": 1}


def load(path, kind):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[kind]:
        raise SystemExit(f"{kind}: not the pinned ACVP file (commit {COMMIT})")
    doc = json.loads(data)
    if doc.get("algorithm") != "SLH-DSA" or doc.get("mode") != kind or doc.get("revision") != "FIPS205":
        raise SystemExit(f"{kind}: unexpected vector set header")
    cases = {}
    for group in doc["testGroups"]:
        for test in group["tests"]:
            cases[test["tcId"]] = (group, test)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sigver", type=Path)
    parser.add_argument("siggen", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = {"sigVer": load(args.sigver, "sigVer"), "sigGen": load(args.siggen, "sigGen")}

    blob = bytearray()

    def put(data):
        offset = len(blob)
        blob.extend(data)
        return offset

    rows, notes = [], []
    for kind, tc, interface, valid, reason in SELECTED:
        group, test = files[kind][tc]
        if group["parameterSet"] != PARAMETER_SET or group["signatureInterface"] != interface:
            raise SystemExit(f"{kind} {tc}: not {PARAMETER_SET} {interface}")
        if interface == "external" and group.get("preHash") != "pure":
            raise SystemExit(f"{kind} {tc}: not pure SLH-DSA")
        if test.get("hashAlg", "none") != "none":
            raise SystemExit(f"{kind} {tc}: pre-hashed")
        if kind == "sigVer":
            if test["testPassed"] is not valid or test["reason"] != reason:
                raise SystemExit(f"{kind} {tc}: NIST's verdict differs from the selection")
        else:
            if len(test["signature"]) != 2 * SIGNATURE_BYTES:
                raise SystemExit(f"{kind} {tc}: signature length")
            # sk = SK.seed || SK.prf || PK.seed || PK.root (FIPS 205 Figure 15).
            if bytes.fromhex(test["sk"])[32:] != bytes.fromhex(test["pk"]):
                raise SystemExit(f"{kind} {tc}: public key is not the private key's")
        pk = bytes.fromhex(test["pk"])
        message = bytes.fromhex(test["message"])
        context = bytes.fromhex(test.get("context", "")) if interface == "external" else b""
        signature = bytes.fromhex(test["signature"])
        if len(pk) != 32 or len(context) > 255:
            raise SystemExit(f"{kind} {tc}: key or context length")
        if valid and len(signature) != SIGNATURE_BYTES:
            raise SystemExit(f"{kind} {tc}: a valid case must have a {SIGNATURE_BYTES}-byte signature")
        flags = (interface == "external") | (valid << 1)
        rows.append((put(pk), put(message), len(message), put(context), len(context),
                     put(signature), len(signature), flags, SOURCE[kind] << 16 | tc))
        notes.append(f"{kind} tcId {tc}, {interface}, {'valid' if valid else reason}, "
                     f"message {len(message)} B, context {len(context)} B, signature {len(signature)} B")

    target = Path(__file__).resolve().parents[1] / "crates/tensor-gpu/kernels/crypto/slh_dsa_vectors.cuh"
    max_message = max(row[2] for row in rows)
    max_signature = max(row[6] for row in rows)
    lines = [
        "#pragma once",
        "// Public data only. Generated by tests/slh_dsa_vectors.py; do not edit.",
        f"// NIST ACVP-Server commit {COMMIT} (RELEASE/v1.1.0.44, 2026-12-01),",
        "// gen-val/json-files/SLH-DSA-sig{Ver,Gen}-FIPS205/internalProjection.json, SLH-DSA-SHA2-128s.",
        "// flags: 1 external interface (Algorithm 24, pure, with context), else internal (Algorithm 20);",
        "//        2 NIST says it verifies. source_tc: (0 sigVer, 1 sigGen) << 16 | ACVP tcId.",
        "namespace tc::crypto::slh_fixtures {",
        "struct Vector { uint32_t key, message, message_len, context, context_len, signature, signature_len, flags, source_tc; };",
        "static __device__ const uint8_t BYTES[] = {",
    ]
    lines += ["  " + ",".join(f"0x{b:02x}" for b in blob[i:i + 32]) + "," for i in range(0, len(blob), 32)]
    lines += ["};", "static __device__ __constant__ const Vector CASES[] = {"]
    lines += ["  {" + ",".join(map(str, row)) + "}, // " + note for row, note in zip(rows, notes)]
    lines += ["};",
              f"constexpr uint32_t COUNT = {len(rows)}, MAX_MESSAGE = {max_message}, MAX_SIGNATURE = {max_signature};",
              "} // namespace tc::crypto::slh_fixtures", ""]
    rendered = "\n".join(lines)
    if args.check:
        if target.read_text() != rendered:
            raise SystemExit("SLH-DSA fixtures differ from the pinned ACVP data")
    else:
        target.write_text(rendered)
    valid = sum(row[7] >> 1 for row in rows)
    print(f"{len(rows)} SLH-DSA-SHA2-128s ACVP cases ({valid} valid, {len(rows) - valid} invalid), "
          f"{len(blob)} bytes")


if __name__ == "__main__":
    main()
