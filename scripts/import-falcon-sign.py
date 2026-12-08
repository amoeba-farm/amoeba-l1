#!/usr/bin/env python3
"""Import the pinned Falcon det512 integer-emulated signing arithmetic for CUDA.

Only portability changes are made: select the upstream portable/FPEMU branches,
annotate functions/tables for CUDA and spell C's implicit void-pointer casts.
No native floating point, replacement sampler, host RNG or CPU signing fallback.

One structural change (`acyclic`, `acyclic_tree`): each recursive tree walk becomes
one function per tree level, a template on the level, each level calling the
next one down. The statements, the operations and their order are upstream's;
only the recursion's `logn` becomes a compile-time constant. ptxas 12.9
miscompiles the recursive form as relocatable code when several lanes of a warp
sign (found 11 November 2026), and a call graph
without a cycle lets the linker size the stack.

--diagnostic emits test-only profiling/fault variants to an explicit external
--output after checking the same pins. The canonical rendering is unchanged.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

PIN = "19f185792c39326bebc173b2a100c2c247423be3"
HASHES = {
    "codec.c": "01c33a46d0b53bbc532a052ca243e9d995cae88a358b9c9b88917f2a863c8f2c",
    "common.c": "5e0bd5caa0e4029c3d154ac816e03a12ad61910baa4ddc999d6f9f63507f17fa",
    "vrfy.c": "fe4a8f18564ee6d9e0eb7a0ad2d499352ec0e587038250d1865f57e329b97b44",
    "fpr.h": "f1d04e17b8c99ae6c649406d0379721b24db428d047c9bea3b26686806deca72",
    "fpr.c": "6b9cd10b6a849ecc4cfc1f2f159d147fc94df4545f571618f7ef8e78a2d26c48",
    "inner.h": "d1d3a586691242c82b64aa9c788d7b9d06808dd695cf25c1e8a80ebdf392459f",
    "fft.c": "e61a5af0b998f9701e5de783899eb2dffb0169fc78ce38574f1a9975bf15ad0a",
    "rng.c": "7968e4049a747cea06f3fca468894a6d3066681c347ee2b2921c211576e76c08",
    "sign.c": "79ed0e185b757459ffc8292aed1e79d71efd6a082600d8ba0984850eb039ed9a",
}
RETURNS = r"(?:uint\d+_t|int\d+_t|unsigned|int|void|size_t|fpr)"


def function(code, name):
    match = re.search(r"^(?:static\s+)?(?:inline\s+)?" + RETURNS +
                      r"\s*\n" + re.escape(name) + r"\(", code, re.M)
    if not match:
        raise ValueError(f"missing function {name}")
    body = code.index("{", match.end())
    depth, end = 1, body + 1
    while depth:
        depth += (code[end] == "{") - (code[end] == "}")
        end += 1
    return code[match.start():end]


def structure(code, name):
    end = code.index("} " + name + ";") + len(name) + 3
    start = code.rfind("typedef struct {", 0, end)
    return code[start:end]


def portable(code):
    code = re.sub(r"^#include.*$", "", code, flags=re.M)
    prelude = """
#define FALCON_FPEMU 1
#define FALCON_FPNATIVE 0
#define FALCON_AVX2 0
#define FALCON_FMA 0
#define FALCON_ASM_CORTEXM4 0
#define FALCON_LE 1
#define FALCON_UNALIGNED 0
#define TARGET_AVX2
#define restrict __restrict__
#define Zf(name) name
#define MKN(logn) ((size_t)1 << (logn))
"""
    return subprocess.run(["cc", "-E", "-P", "-undef", "-nostdinc", "-x", "c", "-"],
                          input=prelude + code, text=True, capture_output=True, check=True).stdout


def annotate(code):
    code = re.sub(r"^(?:static\s+)?(inline\s+)?(" + RETURNS + r")\s+(\w+)\s*\(",
                  lambda m: "static __device__ " + ("inline " if m[1] else "") + m[2] + " " + m[3] + "(",
                  code, flags=re.M)
    # Tables remain exact bit patterns; none use the GPU floating-point unit.
    code = re.sub(r"^(static |extern )?const fpr ",
                  lambda m: (m[1] or "") + "__device__ __constant__ const fpr ", code, flags=re.M)
    code = code.replace("buf = in;", "buf = (const uint8_t *)in;")
    code = code.replace("buf = out;", "buf = (uint8_t *)out;")
    code = code.replace("spc = ctx;", "spc = (sampler_context *)ctx;")
    code = code.replace("memmove(", "move_bytes(")
    return code


def acyclic(code):
    head = ("static __device__ void ffSampling_fft_dyntree(samplerZ samp, void *samp_ctx,\n"
            " fpr *__restrict__ t0, fpr *__restrict__ t1,\n"
            " fpr *__restrict__ g00, fpr *__restrict__ g01, fpr *__restrict__ g11,\n"
            " unsigned orig_logn, unsigned logn, fpr *__restrict__ tmp)\n{\n")
    start = code.index(head)
    end = code.index("static __device__ int do_sign_dyn(", start)
    body = code[start + len(head):end]
    leaf_start = body.index(" if (logn == 0) {\n")
    leaf_end = body.index("\n  return;\n }\n", leaf_start) + len("\n  return;\n }\n")
    declarations, leaf, rest = body[:leaf_start], body[leaf_start:leaf_end], body[leaf_end:]
    leaf = leaf.replace(" if (logn == 0) {", " if constexpr (LOGN == 0) {", 1)
    leaf = leaf.replace("\n  return;\n }\n", "\n  return;\n } else {\n const unsigned logn = LOGN;\n")
    calls = len(re.findall(r"ffSampling_fft_dyntree\(samp, samp_ctx,", rest))
    rest = re.sub(r"ffSampling_fft_dyntree\(samp, samp_ctx,", "ffSampling_level<LOGN - 1>(samp, samp_ctx,", rest)
    rest = rest.replace("orig_logn, logn - 1,", "orig_logn,")
    if calls != 2 or rest.count("ffSampling_level<LOGN - 1>") != 2 or not rest.endswith("}\n"):
        raise SystemExit("ffSampling_fft_dyntree no longer has the expected shape")
    level = ("// One function per tree level (see the import script): no cycle in the call graph.\n"
             "template<unsigned LOGN> static __device__ __noinline__ void ffSampling_level(samplerZ samp, void *samp_ctx,\n"
             " fpr *__restrict__ t0, fpr *__restrict__ t1,\n"
             " fpr *__restrict__ g00, fpr *__restrict__ g01, fpr *__restrict__ g11,\n"
             " unsigned orig_logn, fpr *__restrict__ tmp)\n{\n" +
             declarations + leaf + rest[:-2] + " }\n}\n")
    dispatch = head + " switch (logn) {\n" + "".join(
        f" case {k}: ffSampling_level<{k}>(samp, samp_ctx, t0, t1, g00, g01, g11, orig_logn, tmp); return;\n"
        for k in range(11)) + " }\n}\n"
    return code[:start] + level + dispatch + code[end:]


def replace_exact(code, before, after, count=1):
    if code.count(before) != count:
        raise ValueError(f"unexpected upstream tree shape: {before!r}")
    return code.replace(before, after)


def device_function(code, name):
    pattern = r"^static __device__ (?:inline )?" + RETURNS + " " + re.escape(name) + r"\("
    matches = list(re.finditer(pattern, code, re.M))
    if len(matches) != 1:
        raise ValueError(f"expected one upstream body: {name}")
    start = matches[0].start()
    end = code.index("{", matches[0].end()) + 1
    depth = 1
    while depth:
        depth += (code[end] == "{") - (code[end] == "}")
        end += 1
    return code[start:end]


def acyclic_tree(code):
    """Retain upstream statements; specialize only public depth and child calls.

    The portable sampler already inlines levels 1 and 2. Its dispatcher starts
    at 1 (as does upstream's supported logn), while LDL/normalize reach level 0.
    Exact anchors and call counts fail closed if any expected shape changes.
    """
    specs = (
        ("ffLDL_fft_inner", "ffLDL_inner_level", "unsigned logn, ",
         "tree, g0, g1, tmp", 0),
        ("ffLDL_binary_normalize", "ffLDL_normalize_level", ", unsigned logn",
         "tree, orig_logn", 0),
        ("ffSampling_fft", "ffSampling_tree_level", "unsigned logn,\n ",
         "samp, samp_ctx, z0, z1, tree, t0, t1, tmp", 1),
    )
    for name, level_name, parameter, arguments, first in specs:
        original = device_function(code, name)
        head, body = original.split("\n{\n", 1)
        head = replace_exact(head, parameter, "")
        head = replace_exact(head, "static __device__ void " + name,
                             "template<unsigned LOGN> static __device__ __noinline__ void " + level_name)
        body = replace_exact(body, name + "(", level_name + "<LOGN - 1>(", 2)
        if name == "ffLDL_fft_inner":
            body = replace_exact(body, " if (n == 1) {", " if constexpr (LOGN == 0) {")
            body = replace_exact(body, "  return;\n }\n", "  return;\n } else {\n")
            body = replace_exact(body, ", logn - 1, tmp);", ", tmp);", 2)
            body = body[:-1] + " }\n}"
        elif name == "ffLDL_binary_normalize":
            body = replace_exact(body, " if (n == 1) {", " if constexpr (LOGN == 0) {")
            body = replace_exact(body, "orig_logn, logn - 1);", "orig_logn);", 2)
        else:
            body = replace_exact(body, " if (logn == 2) {", " if constexpr (LOGN == 2) {")
            body = replace_exact(body, " if (logn == 1) {", " else if constexpr (LOGN == 1) {")
            body = replace_exact(body, " n = (size_t)1 << logn;", " else {\n n = (size_t)1 << logn;")
            body = replace_exact(body, ", logn - 1, tmp + n);", ", tmp + n);", 2)
            body = body[:-1] + " }\n}"
        if name + "(" in body or body.count(level_name + "<LOGN - 1>") != 2:
            raise ValueError(f"recursive call escaped specialization: {name}")
        level = ("// Public depth specialization: upstream operations and order, no recursive call.\n" +
                 head + "\n{\n const unsigned logn = LOGN;\n" + body)
        dispatch = original.split("\n{\n", 1)[0] + "\n{\n switch (logn) {\n" + "".join(
            f" case {k}: {level_name}<{k}>({arguments}); return;\n" for k in range(first, 11)) + " }\n}"
        code = replace_exact(code, original, level + "\n" + dispatch)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, help="write an isolated test import instead of the canonical header")
    p.add_argument("--diagnostic", choices=("profile", "profile-detail", "sampler-table", "fft-stage", "one-attempt",
                                                  "native-binary64"),
                   help="TEST ONLY: instrumentation or deliberate defect; requires --output outside the repository")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output and args.output.resolve().is_relative_to(root.parent):
        raise SystemExit("--output must be outside the repository")
    if args.diagnostic and not args.output:
        raise SystemExit("diagnostic imports require --output outside the repository")
    if args.check and (args.output or args.diagnostic):
        raise SystemExit("--check checks only the canonical pinned import")
    sources = {}
    for name, want in HASHES.items():
        data = (args.source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != want:
            raise SystemExit(f"pinned Falcon source mismatch: {name}")
        sources[name] = data.decode()
    inner = sources["inner.h"]
    chunks = [sources["fpr.h"], sources["fpr.c"], sources["fft.c"],
              structure(inner, "prng"), "void Zf(prng_refill)(prng *p);",
              function(inner, "prng_get_u64"), function(inner, "prng_get_u8"),
              structure(inner, "sampler_context"),
              "typedef int (*samplerZ)(void *ctx, fpr mu, fpr sigma);"]
    chunks += [function(sources["rng.c"], n) for n in ("Zf(prng_init)", "Zf(prng_refill)")]
    chunks += [function(sources["codec.c"], n) for n in ("Zf(trim_i8_decode)", "Zf(comp_encode)")]
    chunks += [function(sources["common.c"], "Zf(is_short_half)")]
    chunks += [function(sources["vrfy.c"], n) for n in (
        "mq_conv_small", "mq_montysqr", "mq_div_12289", "Zf(complete_private)")]
    chunks += [function(sources["sign.c"], n) for n in (
        "smallints_to_fpr", "Zf(gaussian0_sampler)", "BerExp", "Zf(sampler)",
        "ffSampling_fft_dyntree", "do_sign_dyn", "Zf(sign_dyn)")]
    chunks += [function(sources["sign.c"], n) for n in (
        "ffLDL_treesize", "ffLDL_fft_inner", "ffLDL_fft", "ffLDL_binary_normalize",
        "skoff_b00", "skoff_b01", "skoff_b10", "skoff_b11", "skoff_tree",
        "Zf(expand_privkey)", "ffSampling_fft", "do_sign_tree", "Zf(sign_tree)")]
    code = acyclic_tree(acyclic(annotate(portable("\n\n".join(chunks)))))
    if re.search(r"\b(float|double|__asm__)\b", code):
        raise SystemExit("non-integer signing path slipped into the import")
    license_header = sources["fpr.c"].split('#include')[0]
    rendered = ("#pragma once\n// Generated by scripts/import-falcon-sign.py; do not edit arithmetic.\n"
                f"// Algorand/falcon {PIN}; portable integer FPEMU only.\n" + license_header +
                '#include "falcon_arithmetic.cuh"\n#include "shake.cuh"\n#include <string.h>\n'
                "namespace tc::crypto::falcon {\n"
                "using inner_shake256_context = Shake256;\n"
                "static __device__ void inner_shake256_extract(Shake256* h, uint8_t* out, size_t n) {\n"
                "  for (size_t i = 0; i < n; ++i) out[i] = shake_byte(*h);\n}\n" +
                "static __device__ void move_bytes(void* out, const void* in, size_t n) {\n"
                "  auto d = (uint8_t*)out; auto s = (const uint8_t*)in;\n"
                "  if ((uintptr_t)d < (uintptr_t)s) for (size_t i = 0; i < n; ++i) d[i] = s[i];\n"
                "  else for (size_t i = n; i; --i) d[i-1] = s[i-1];\n}\n" +
                code + "\n} // namespace tc::crypto::falcon\n")
    target = Path(__file__).resolve().parents[1] / "crates/tensor-gpu/kernels/crypto/falcon_sign_arithmetic.cuh"
    if args.output:
        if args.output.resolve() == target:
            raise SystemExit("use the default import to update the canonical header")
        target = args.output
    if args.diagnostic:
        # The same source hashes above gate every test variant. The production
        # rendering stays byte-for-byte unchanged; defects never enter it.
        import sys
        sys.path.insert(0, str(root / "tests"))
        from falcon_sign_diagnostics import arithmetic_variant
        rendered = arithmetic_variant(rendered, args.diagnostic)
    if args.check:
        if target.read_text() != rendered:
            raise SystemExit("generated Falcon signing arithmetic differs")
        print("Falcon CUDA signing arithmetic matches pinned import")
    else:
        target.write_text(rendered)
        print("Wrote integer-emulated Falcon CUDA signing arithmetic")


if __name__ == "__main__":
    main()
