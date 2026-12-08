#!/usr/bin/env python3
"""Import the ref10 Ed25519 group arithmetic used on CUDA: fast verification,
and the constant-time fixed-base multiplication a hot (receipt) key signs with.

Source: https://github.com/orlp/ed25519 at 7fa6712ef5d581a6981ec2b08ee623314cd1d1c4
(a portable C arrangement of the SUPERCOP ref10 code; zlib licence, Orson Peters).
Usage: import-ed25519-ref10.py SOURCE_DIR [--check]   (SOURCE_DIR holds fe.c, ge.c, ...)

Two parts are taken.

- Verification: field arithmetic, point decompression, the variable-time
  double-scalar multiplication a*A + b*B and its eight-entry table of small
  multiples of the base point. Nothing there handles a secret, so variable time
  is acceptable. It must never be given a secret.
- Signing (since 10 November 2026, for the validators' hot keys):
  ge_scalarmult_base, which computes a*B for a secret a in a fixed sequence of
  operations, selecting each table entry with constant-time conditional moves
  (fe_cmov, cmov, select, equal, negative) over every entry of the 32x8
  fixed-base table, and ge_p3_tobytes to encode the result.

The scalar arithmetic and SHA-512 are NOT imported: Tensor keeps its existing
TweetNaCl import for those (reduce and modL there run in a fixed sequence of
operations too), and TweetNaCl's own signer as the reference this code is
checked against.

The import changes no arithmetic. It selects functions, adds CUDA device
annotations, puts the file's three field constants in constant memory and its
two tables (Bi, base) in global memory, and wraps everything
in a namespace. Tensor's wrapper (crypto/ed25519.cuh) keeps every acceptance
rule it had: canonical S, canonical and prime-order A, non-identity A and R.
"""
import argparse
import hashlib
from pathlib import Path
import re

REVISION = "7fa6712ef5d581a6981ec2b08ee623314cd1d1c4"
FILES = {
    "fe.c": "71082937da43def6ecaf7811c23410bd8ea763969dfec67383f8129b12b1926d",
    "fe.h": "0476ae2ebb86978d1e0b9fbeb63dcddd7566d6b74806db47dda7688df74aaafb",
    "ge.c": "c3bb834817edea83d843828a75af19867b93144d15140eadfd9784d40cf11409",
    "ge.h": "b16be2ea1731d9212933e7beeaef6882145fdcdaebdff9996efb5cf97faa2651",
    "precomp_data.h": "c7d63a8b7ecd7bc6a3ac2b826a540a69dee0fc7e8bf3b00ef5dd98ce00a7c224",
}
FE = ("load_3", "load_4", "fe_0", "fe_1", "fe_add", "fe_copy", "fe_frombytes", "fe_invert",
      "fe_isnegative", "fe_isnonzero", "fe_mul", "fe_neg", "fe_pow22523", "fe_sq", "fe_sq2",
      "fe_sub", "fe_tobytes", "fe_cmov")
GE = ("ge_add", "slide", "ge_double_scalarmult_vartime", "ge_frombytes_negate_vartime",
      "ge_madd", "ge_msub", "ge_p1p1_to_p2", "ge_p1p1_to_p3", "ge_p2_0", "ge_p2_dbl",
      "ge_p3_dbl", "ge_p3_to_cached", "ge_p3_to_p2", "ge_sub", "ge_tobytes",
      # Constant-time fixed-base multiplication, for signing with a secret scalar.
      "ge_p3_0", "ge_p3_tobytes", "equal", "negative", "cmov", "select", "ge_scalarmult_base")
# Shared instead of cloned into every caller. This changes no arithmetic.
NOINLINE = ("fe_mul", "fe_sq", "fe_sq2", "fe_invert", "fe_pow22523", "fe_tobytes", "fe_frombytes",
            "ge_double_scalarmult_vartime", "ge_frombytes_negate_vartime", "ge_scalarmult_base")
RETURNS = r"(?:static\s+)?(?:void|int|uint64_t|unsigned char)"


def function(code, name):
    match = re.search(r"^" + RETURNS + r"\s+" + re.escape(name) + r"\(", code, re.M)
    if not match:
        raise SystemExit(f"missing function {name}")
    end = code.index("{", match.end()) + 1
    depth = 1
    while depth:
        depth += (code[end] == "{") - (code[end] == "}")
        end += 1
    return code[match.start():end]


def constant(code, declaration):
    if code.count(declaration) != 1:
        raise SystemExit(f"constant location changed: {declaration}")
    start = code.index(declaration)
    return code[start:code.index("};", start) + 2]


def annotate(text, name):
    head = re.match(r"(?:static\s+)?(void|int|uint64_t|unsigned char)\s+" + re.escape(name) + r"\(", text)
    marks = "static __device__ __noinline__ " if name in NOINLINE else "static __device__ "
    return marks + head.group(1) + " " + name + "(" + text[head.end():]


def render(source):
    code = {}
    for name, expected in FILES.items():
        raw = (source / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise SystemExit(f"pinned source mismatch: {name}")
        code[name] = raw.decode()
    structs = re.findall(r"typedef struct \{.*?\} ge_\w+;", code["ge.h"], re.S)
    if len(structs) != 5 or code["fe.h"].count("typedef int32_t fe[10];") != 1:
        raise SystemExit("type definitions changed")
    constants = [constant(code["ge.c"], "static const fe d = {"),
                 constant(code["ge.c"], "static const fe sqrtm1 = {"),
                 constant(code["ge.c"], "static const fe d2 = {")]
    table = constant(code["precomp_data.h"], "static const ge_precomp Bi[8] = {")
    # The fixed-base table: base[i][j] = (j+1) * 256^i * B. Every entry of a row
    # is read for every digit (select), so which one is used does not show.
    fixed = constant(code["precomp_data.h"], "static const ge_precomp base[32][8] = {")
    if code["precomp_data.h"].index("static const ge_precomp Bi[8] = {") != 0:
        raise SystemExit("base-point multiples table moved")
    functions = [(name, function(code["fe.c"], name)) for name in FE] + \
                [(name, function(code["ge.c"], name)) for name in GE]
    out = ["typedef int32_t fe[10];"] + structs
    # The three field constants go in constant memory. The two tables (Bi, 960
    # bytes; base, 30,720) go in global memory (since 11 November): in constant
    # memory they filled half of the 64 KiB bank, and a module holding them
    # beside another tree's tables (the intra-market fixtures compile the frozen
    # oracle too) passed the bank's size. Same values; select still reads every
    # entry of a row and keeps one by mask (cmov), wherever the row lives.
    out += [c.replace("static const", "static __device__ __constant__ const") for c in constants]
    out += [c.replace("static const", "static __device__ const") for c in [table, fixed]]
    # Declarations first: the upstream files rely on headers for call order.
    for name, text in functions:
        out.append(annotate(text, name).split("{", 1)[0].rstrip() + ";")
    out += [annotate(text, name) for name, text in functions]
    body = "\n\n".join(out)
    # fe_isnonzero defines and removes one local helper macro; nothing else may appear.
    lines = [line.strip() for line in body.splitlines() if line.lstrip().startswith("#")]
    if lines != ["#define F(i) r |= s[i]", "#undef F"]:
        raise SystemExit("unexpected preprocessor line in the selected code")
    return ("#pragma once\n"
            "// Generated by scripts/import-ed25519-ref10.py. Do not edit.\n"
            "// ALTERED SOURCE: selected functions of https://github.com/orlp/ed25519 (revision\n"
            f"// {REVISION}), a portable C arrangement of\n"
            "// SUPERCOP ref10, with CUDA device annotations added, its field constants placed in\n"
            "// constant memory and its tables in global memory. No arithmetic is changed.\n"
            "// Pinned SHA-256 of each upstream file:\n" +
            "".join(f"//   {name}: {digest}\n" for name, digest in FILES.items()) +
            "//\n"
            "// Copyright (c) 2015 Orson Peters <orsonpeters@gmail.com>\n"
            "//\n"
            "// This software is provided 'as-is', without any express or implied warranty. In no\n"
            "// event will the authors be held liable for any damages arising from the use of this\n"
            "// software.\n"
            "//\n"
            "// Permission is granted to anyone to use this software for any purpose, including\n"
            "// commercial applications, and to alter it and redistribute it freely, subject to\n"
            "// the following restrictions:\n"
            "//\n"
            "// 1. The origin of this software must not be misrepresented; you must not claim that\n"
            "//    you wrote the original software. If you use this software in a product, an\n"
            "//    acknowledgment in the product documentation would be appreciated but is not\n"
            "//    required.\n"
            "//\n"
            "// 2. Altered source versions must be plainly marked as such, and must not be\n"
            "//    misrepresented as being the original software.\n"
            "//\n"
            "// 3. This notice may not be removed or altered from any source distribution.\n"
            '#include "../tc.cuh"\nnamespace tc::crypto::ed25519::ref10 {\n' + body +
            "\n} // namespace tc::crypto::ed25519::ref10\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = render(args.source)
    target = Path(__file__).resolve().parents[1] / "crates/tensor-gpu/kernels/crypto/ed25519_ref10.cuh"
    if args.check:
        if target.read_text() != rendered:
            raise SystemExit("generated ref10 Ed25519 arithmetic differs")
        print("ref10 Ed25519 CUDA arithmetic matches pinned import")
    else:
        target.write_text(rendered)
        print("Wrote ref10 Ed25519 CUDA arithmetic")


if __name__ == "__main__":
    main()
