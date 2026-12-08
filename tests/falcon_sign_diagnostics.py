"""Test-only source transforms, invoked by the pinned signing importer.

No production header is patched in place. Profile edits only insert marked
scopes; deleting those markers must recover the exact original source.
"""
import re

NAMES = (
    "other", "key_decode", "complete_private", "rng_transcript_shake", "hash_to_point_shake",
    "basis_gram_target", "fft", "ifft", "tree", "sampler", "gaussian", "ber_exp",
    "prng_seed", "prng_refill", "final_arithmetic", "encoding", "erasure",
    "fpr_add", "fpr_mul", "fpr_div", "fpr_sqrt", "fpr_scaled", "fpr_expm_p63",
    "expand_privkey", "ffldl", "normalize", "tree_sampling", "tree_final_arithmetic",
)
MARK = re.compile(r"/\* PROFILE INSERT BEGIN \*/.*?/\* PROFILE INSERT END \*/", re.S)


def insert(text):
    return "/* PROFILE INSERT BEGIN */" + text + "/* PROFILE INSERT END */"


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"diagnostic anchor changed: {before[:80]!r}")
    return code.replace(before, after)


def scope(name, variable="profile_scope"):
    return f"\n tc_falcon_profile::Scope {variable}({NAMES.index(name)});\n"


def function_scope(code, function, category):
    pattern = re.compile(r"static __device__ (?:(?:inline|__noinline__) )?\w+ " + re.escape(function) + r"\([^;{}]*\)\n\{")
    matches = list(pattern.finditer(code))
    if len(matches) != 1:
        raise ValueError(f"expected one body: {function}")
    at = matches[0].end()
    return code[:at] + insert(scope(category)) + code[at:]


def transform_function(code, name, transform):
    pattern = r"(?:TC_FN|static __device__(?: __noinline__)?) \w+ " + re.escape(name) + r"\([^;{}]*\)\s*\{"
    matches = list(re.finditer(pattern, code))
    if len(matches) != 1:
        raise ValueError(f"expected one function: {name}")
    start, end = matches[0].start(), matches[0].end()
    depth = 1
    while depth:
        depth += (code[end] == "{") - (code[end] == "}")
        end += 1
    return code[:start] + transform(code[start:end]) + code[end:]


def region(code, begin, end, category):
    code = replace_once(code, begin, insert("{ " + scope(category)) + begin)
    return replace_once(code, end, insert("}\n") + end)


def profile_arithmetic(code, detailed):
    original = code
    code = insert('#include "falcon_profile_support.cuh"\n') + code
    for function, category in (
        ("complete_private", "complete_private"), ("do_sign_dyn", "basis_gram_target"),
        ("FFT", "fft"), ("iFFT", "ifft"), ("ffSampling_fft_dyntree", "tree"),
        ("sampler", "sampler"), ("gaussian0_sampler", "gaussian"), ("BerExp", "ber_exp"),
        ("prng_init", "prng_seed"), ("prng_refill", "prng_refill"), ("comp_encode", "encoding"),
        ("expand_privkey", "expand_privkey"), ("ffLDL_fft", "ffldl"),
        ("ffLDL_binary_normalize", "normalize"), ("ffSampling_fft", "tree_sampling"),
        ("do_sign_tree", "basis_gram_target"),
    ):
        code = function_scope(code, function, category)
    # The scope lasts to the end of do_sign_dyn; RAII accounts for both returns.
    anchor = "  t0, t1, g00, g01, g11, logn, logn, t1 + n);"
    code = replace_once(code, anchor, anchor + insert(scope("final_arithmetic", "profile_final")))
    anchor = " ffSampling_fft(samp, samp_ctx, tx, ty, tree, t0, t1, logn, ty + n);"
    code = replace_once(code, anchor, anchor + insert(scope("tree_final_arithmetic", "profile_final")))
    if detailed:
        for name in NAMES[17:23]:
            code = function_scope(code, name, name)
    assert MARK.sub("", code) == original, "profiling must only insert scopes"
    return code


def profile_wrapper(code):
    original = code
    for name in ("clear_sign_scratch", "clear_expanded"):
        code = transform_function(code, name, lambda part: replace_once(
            part, "  volatile uint8_t* bytes =", insert(scope("erasure")) + "  volatile uint8_t* bytes ="))
    def signing(part, expanded):
        if not expanded:
            part = region(part, "  size_t used = 1;", "  Shake256 rng, hash;", "key_decode")
        part = region(part, "  rng = key.rng_prefix;" if expanded else "  shake_init(rng);",
                      "  uint8_t salt[40]", "rng_transcript_shake")
        part = region(part, "  shake_init(hash);", "  sign_tree(s.signature" if expanded else "  sign_dyn(s.signature",
                      "hash_to_point_shake")
        anchor = "  volatile uint8_t* rng_bytes ="
        return replace_once(part, anchor, insert(scope("erasure", "profile_rng_clear")) + anchor)
    code = transform_function(code, "sign", lambda part: signing(part, False))
    code = transform_function(code, "sign_expanded", lambda part: signing(part, True))
    def expansion(part):
        part = region(part, "  size_t used = 1;", "  expand_privkey(", "key_decode")
        return region(part, "  shake_init(out.rng_prefix);", "  out.ready = 1;", "rng_transcript_shake")
    code = transform_function(code, "expand_private", expansion)
    assert MARK.sub("", code) == original, "profiling must only insert scopes"
    return code


def one_attempt(code):
    # Test safety from the task's display-GPU rule (<0.45 s per launch). A bad
    # FFT can make the norm retry infinite. This separate control/variant exits
    # after one candidate, leaving an unencodable sentinel on rejection. It is
    # never imported into production and does not count a watchdog as detection.
    def candidate(part):
        anchor = " ftmp = (fpr *)tmp;\n for (;;) {"
        part = replace_once(part, anchor, " ftmp = (fpr *)tmp;\n for (size_t i = 0; i < ((size_t)1 << logn); ++i) sig[i] = 32767;\n {")
        anchor = "  if (do_sign_tree(samp, samp_ctx, sig,\n   expanded_key, hm, logn, ftmp))\n  {\n   break;\n  }"
        return replace_once(part, anchor, "  (void)do_sign_tree(samp, samp_ctx, sig,\n   expanded_key, hm, logn, ftmp);")
    return transform_function(code, "sign_tree", candidate)


def arithmetic_variant(code, variant):
    if variant.startswith("profile"):
        return profile_arithmetic(code, variant == "profile-detail")
    if variant == "sampler-table":
        # A changed high limb, not a one-bit change almost never sampled.
        return replace_once(code, "10745844u, 3068844u, 3741698u,", "10000000u, 3068844u, 3741698u,")
    if variant == "fft-stage":
        # Break the target FFT after expansion; the key/tree remain intact.
        # The norm may reject, hence the separate one-attempt tree control.
        begin = code.index("static __device__ void FFT(")
        end = code.index("static __device__ void iFFT(", begin)
        faulty = code[begin:end].replace("void FFT(", "void FFT_drop_stage(", 1)
        faulty = replace_once(faulty, "for (u = 1, m = 2; u < logn; u ++, m <<= 1)",
                              "for (u = 1, m = 2; u + 1 < logn; u ++, m <<= 1)")
        code = code[:end] + faulty + code[end:]
        code = transform_function(code, "do_sign_tree", lambda part:
                                  replace_once(part, " FFT(t0, logn);", " FFT_drop_stage(t0, logn);"))
        return one_attempt(code)
    if variant == "one-attempt":
        return one_attempt(code)
    if variant == "native-binary64":
        return native_binary64(code)
    raise ValueError(variant)


def native_binary64(code):
    """TEST ONLY, never imported into production (security decision pending).

    fpr_add and fpr_mul run on the card's binary64 unit with the explicit
    round-to-nearest intrinsics (__dadd_rn, __dmul_rn: never contracted into a
    fused multiply-add). fpr is IEEE binary64's bit pattern in both forms, so
    only these two bodies change; fpr_sub/fpr_sqr call them, fpr_neg/half/
    double stay bit operations, and fpr_div, fpr_sqrt, fpr_scaled, fpr_of,
    fpr_rint/floor/trunc and fpr_expm_p63 stay emulated (the card's division
    and square root are multi-instruction sequences with special-case paths).
    The emulated bodies are kept, renamed, so the diff is just the two wrappers.
    """
    for name, intrinsic in (("fpr_add", "__dadd_rn"), ("fpr_mul", "__dmul_rn")):
        head = f"static __device__ fpr {name}(fpr x, fpr y)\n{{"
        native = (f"static __device__ fpr {name}(fpr x, fpr y)\n{{\n"
                  f" return (fpr)__double_as_longlong({intrinsic}(__longlong_as_double((long long)x), "
                  f"__longlong_as_double((long long)y)));\n}}\n"
                  f"static __device__ fpr {name}_emulated(fpr x, fpr y)\n{{")
        code = replace_once(code, head, native)
    return code
