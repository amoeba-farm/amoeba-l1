#!/usr/bin/env python3
"""Compile one kernel source (.cu) into a cubin or fatbin, fast.

Two ways to the same machine code:

- split (the default): nvcc writes the whole-program PTX once per compute
  architecture, as it does inside an ordinary `nvcc -fatbin` build; ptxas then
  compiles that PTX as relocatable code (`ptxas -c`), one function at a time and
  `--jobs` functions in parallel, and nvlink links the result into one cubin.
  The sources and the front end are unchanged. ptxas no longer compiles a
  kernel's whole call graph as one unit, which is where the time and the memory
  of the big kernels went.
- single (`--single`): the ordinary one-step `nvcc` build, for comparison and
  for any suite not yet run on the split build.

The split build refuses a kernel whose stack the linker cannot size: a cycle
in its call graph (recursion, direct or mutual), an indirect call, or nvlink's
"stack size ... cannot be statically determined". ptxas 12.9 miscompiled such a
kernel (the recursive Falcon tree sampler with several lanes of a warp: wrong
signatures, hangs; found 11 November 2026).
It then stops with the reason, or, with `--fallback` (or TENSOR_SPLIT_FALLBACK=1),
builds that kernel the one-step way and says why. `--audit` only reports.

`--fast` adds `-Ofc=mid` (nvcc's fast-compile level) to both stages. It is for
correctness-only test builds whose suite pins its results; timing-sensitive
tests and every benchmark number use a build without it.

Two options for the runtime's 22-minute front end, both off by default:

- `--noinline-certificates` builds with `-DTC_NOINLINE_CERTIFICATES=1`: two
  certificate constructors in protocol/hotstuff.cuh become real calls. It
  changes code generation, so a build with it is a different binary; the
  record lists the suites it passed.
- `--front-cache DIR` (or TENSOR_FRONT_CACHE) keeps the PTX of each front-end
  input (the preprocessed source, cicc's command line, the toolkit) and the
  cubin of each PTX: a rebuild whose preprocessed source did not change costs
  the preprocessor and nothing else. The output is byte-identical to a build
  without the cache. scripts/front_cache.py.

The output is a fatbin unless it is named *.cubin and there is one target.
cuModuleLoad, cuModuleLoadData and the Rust loader take either.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptx_callgraph import guard  # noqa: E402
import front_cache  # noqa: E402

# CUDA 12.9: TENSOR_CUDA_HOME, else CUDA_HOME, else /usr/local/cuda. The DOCA headers (--gpunetio only):
# TENSOR_GPUNETIO_ROOT, which has no default.
CUDA = Path(os.environ.get("TENSOR_CUDA_HOME") or os.environ.get("CUDA_HOME") or "/usr/local/cuda")
SDK = Path(os.environ["TENSOR_GPUNETIO_ROOT"]) if os.environ.get("TENSOR_GPUNETIO_ROOT") else None
RELEASE_TARGETS = "sm_75,sm_86,compute_75"


def run(command, verbose):
    if verbose:
        print("+", " ".join(map(str, command)), file=sys.stderr, flush=True)
    subprocess.run([str(c) for c in command], check=True)


def targets(text):
    out = []
    for t in filter(None, (s.strip() for s in text.split(","))):
        kind, _, number = t.partition("_")
        if kind not in ("sm", "compute") or not number.isdigit():
            raise SystemExit(f"target {t!r} is not sm_NN or compute_NN")
        out.append((kind, number))
    if not out:
        raise SystemExit("no targets")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Extra nvcc arguments go after --, for example: -- -lineinfo -I DIR")
    p.add_argument("source", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--targets", default=os.environ.get("TENSOR_CUDA_TARGETS", "sm_75"),
                   help=f"comma-separated sm_NN / compute_NN (default sm_75; release: {RELEASE_TARGETS})")
    p.add_argument("--single", action="store_true", help="the ordinary one-step nvcc build")
    p.add_argument("--jobs", type=int, default=4, help="functions ptxas compiles at once (split build)")
    p.add_argument("--ptxas-opt", default="", help="ptxas optimisation level, e.g. 1 for -O1 (default: ptxas's own, 3)")
    p.add_argument("--fast", action="store_true", help="-Ofc=mid in both stages: correctness-only test builds")
    p.add_argument("--gpunetio", action="store_true", help="add the pinned DOCA GPUNetIO include directories")
    p.add_argument("--keep-dir", type=Path, help="keep the PTX and the intermediate cubins here")
    p.add_argument("--fallback", action="store_true", default=os.environ.get("TENSOR_SPLIT_FALLBACK") == "1",
                   help="build a kernel the guard refuses the one-step way instead of stopping")
    p.add_argument("--audit", action="store_true", help="run the split build's guard only; print its verdict")
    p.add_argument("--unguarded", action="store_true",
                   help="split build even where the guard refuses (only tests/build_equivalence.cu, which tests the toolchain)")
    p.add_argument("--noinline-certificates", action="store_true",
                   help="-DTC_NOINLINE_CERTIFICATES=1: the runtime's front end in a third of the time "
                        "(protocol/hotstuff.cuh). Changes code generation; off by default")
    p.add_argument("--front-cache", type=Path, default=os.environ.get("TENSOR_FRONT_CACHE") or None,
                   help="split build: reuse the PTX of an unchanged front-end input, and the cubin of an "
                        "unchanged PTX, from this directory (TENSOR_FRONT_CACHE; scripts/front_cache.py). Off by default")
    p.add_argument("--verbose", action="store_true")
    # Extra nvcc arguments (-lineinfo, -D..., -I ...) follow `--`, after every other option.
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.nvcc_args = extra
    nvcc = os.environ.get("TENSOR_NVCC", str(CUDA / "bin/nvcc"))
    bindir = Path(nvcc).resolve().parent
    ptxas, nvlink, fatbinary = bindir / "ptxas", bindir / "nvlink", bindir / "fatbinary"
    want = targets(a.targets)
    front = ["-std=c++17", "-O3", *a.nvcc_args]
    if a.gpunetio:
        if SDK is None:
            sys.exit("--gpunetio needs TENSOR_GPUNETIO_ROOT (the pinned DOCA 3.5 headers)")
        front += ["-I", SDK / "opt/mellanox/doca/include", "-I", SDK / "usr/include"]
    if a.fast:
        front.append("-Ofc=mid")
    if a.noinline_certificates:
        front.append("-DTC_NOINLINE_CERTIFICATES=1")
    ptxas_flags = []
    if a.ptxas_opt and not a.fast:
        ptxas_flags.append(f"-O{a.ptxas_opt}")
    if a.fast:
        ptxas_flags += ["-Ofc", "mid"]
    out = a.output.resolve()
    cubin_out = out.suffix == ".cubin"
    if cubin_out and (len(want) != 1 or want[0][0] != "sm"):
        raise SystemExit("a .cubin output holds one sm_NN target; name the output .fatbin")
    def single():
        command = [nvcc, "-cubin" if cubin_out else "-fatbin", *front]
        for kind, n in want:
            command += ["-gencode", f"arch=compute_{n},code={kind}_{n}"]
        if ptxas_flags:
            command.append("-Xptxas=" + ",".join(ptxas_flags))
        if a.keep_dir:
            a.keep_dir.mkdir(parents=True, exist_ok=True)
            command += ["--keep", "--keep-dir", a.keep_dir]
        run([*command, a.source, "-o", out], a.verbose)
    if a.single:
        return single()
    work = Path(tempfile.mkdtemp(prefix="kernel-build-"))
    try:
        ptx = {}
        for n in sorted({n for _, n in want}):
            ptx[n] = work / f"compute_{n}.ptx"
            if a.front_cache:
                front_cache.ptx(nvcc, [*front, f"-arch=compute_{n}"], a.source, ptx[n], a.front_cache, a.verbose)
            else:
                run([nvcc, "-ptx", *front, f"-arch=compute_{n}", a.source, "-o", ptx[n]], a.verbose)
        reasons = []
        images = []
        for kind, n in want:
            if kind == "compute":
                images.append(f"--image3=kind=ptx,sm={n},file={ptx[n]}")
                continue
            relocatable, linked = work / f"sm_{n}.relocatable.cubin", work / f"sm_{n}.cubin"
            ptxas_args = [f"-arch=sm_{n}", "-m64", "-c", f"--split-compile={a.jobs}", *ptxas_flags]
            def back():
                run([ptxas, *ptxas_args, ptx[n], "-o", relocatable], a.verbose)
                if a.verbose:
                    print("+", nvlink, f"-arch=sm_{n}", relocatable, "-o", linked, file=sys.stderr, flush=True)
                linking = subprocess.run([str(nvlink), f"-arch=sm_{n}", str(relocatable), "-o", str(linked)],
                                         capture_output=True, text=True)
                if linking.returncode:
                    sys.stderr.write(linking.stderr)
                    raise SystemExit(f"nvlink failed: {a.source}")
                return linking.stderr
            if a.front_cache:
                link_log = front_cache.cubin(nvcc, [*ptxas_args, f"nvlink -arch=sm_{n}"], ptx[n], linked,
                                             a.front_cache, back, a.source)
            else:
                link_log = back()
            sys.stderr.write(link_log)
            for r in guard(ptx[n], link_log):
                if r not in reasons:
                    reasons.append(r)
            images.append(f"--image3=kind=elf,sm={n},file={linked}")
        if a.audit:
            print(json.dumps({"source": str(a.source), "split_build": "refused" if reasons else "allowed",
                              "reasons": reasons}), flush=True)
            raise SystemExit(1 if reasons else 0)
        if reasons and not a.unguarded:
            why = f"{a.source}: the split build cannot size this kernel's stack: " + "; ".join(reasons)
            if not a.fallback:
                raise SystemExit(why + ". Remove the construct, or pass --fallback (TENSOR_SPLIT_FALLBACK=1) "
                                 "to build this kernel the one-step way.")
            print(why + "; building it the one-step way (--fallback).", file=sys.stderr, flush=True)
            return single()
        if cubin_out:
            shutil.copyfile(work / f"sm_{want[0][1]}.cubin", out)
        else:
            run([fatbinary, f"--create={out}", "-64", *images], a.verbose)
        if a.keep_dir:
            a.keep_dir.mkdir(parents=True, exist_ok=True)
            for f in work.iterdir():
                shutil.copy2(f, a.keep_dir / f.name)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
