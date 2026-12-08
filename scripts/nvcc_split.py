#!/usr/bin/env python3
"""An `nvcc` that builds -fatbin and -cubin outputs the split way.

For the build scripts and broken-build runners that take a compiler
(`TENSOR_NVCC=.../nvcc_split.py`, or `--nvcc .../nvcc_split.py`): they call
`nvcc -fatbin|-cubin [flags] FILE.cu -o OUT` as before, and this runs the same
front end on the same source and flags, then `ptxas -c --split-compile` and
`nvlink`, as `scripts/kernel_build.py` and `build.rs` do since 11 November
2026. `-Xptxas` options go to ptxas;
`--keep --keep-dir DIR` leaves the PTX in DIR as `<source stem>.ptx` (what
`tests/ptx_vector_alignment.py` reads). Any other use (`--version`, `-E`,
`-ptx`, several sources) is handed to the real nvcc unchanged.

The real compiler is `TENSOR_REAL_NVCC`, else `$TENSOR_CUDA_HOME/bin/nvcc`, else
`/usr/local/cuda/bin/nvcc` (CUDA 12.9).

Like kernel_build.py it refuses a kernel whose stack the linker cannot size
(recursion, an indirect call, nvlink's "cannot be statically determined"):
ptxas 12.9 miscompiled one (found 11 November
2026). TENSOR_SPLIT_FALLBACK=1 builds such a kernel with the real
nvcc unchanged instead, and says so.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptx_callgraph import guard  # noqa: E402

REAL = (os.environ.get("TENSOR_REAL_NVCC")
        or os.path.join(os.environ.get("TENSOR_CUDA_HOME") or "/usr/local/cuda", "bin/nvcc"))
JOBS = os.environ.get("TENSOR_PTXAS_JOBS", "4")


def passthrough(argv):
    os.execv(REAL, [REAL, *argv])


def main(argv):
    argv = list(argv)
    mode = None
    out = keep_dir = None
    keep = False
    targets, ptxas, front, sources = [], [], [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if a in ("-fatbin", "-cubin", "--fatbin", "--cubin"):
            mode = a.lstrip("-")
        elif a in ("-o", "--output-file"):
            out = nxt; i += 1
        elif a.startswith("-arch="):
            targets.append(a.split("=", 1)[1])
        elif a in ("-arch", "--gpu-architecture"):
            targets.append(nxt); i += 1
        elif a.startswith("-Xptxas="):
            ptxas += [x for x in a.split("=", 1)[1].split(",") if x]
        elif a == "-Xptxas":
            ptxas += [x for x in nxt.split(",") if x]; i += 1
        elif a == "--keep":
            keep = True
        elif a == "--keep-dir":
            keep_dir = nxt; i += 1
        elif a.startswith("-gencode") or a in ("-E", "-ptx", "--version", "-V", "-c", "-dc"):
            passthrough(argv)
        elif a in ("-I", "-D", "-include", "-isystem", "-Xcompiler"):
            front += [a, nxt]; i += 1
        elif a.endswith(".cu") and not a.startswith("-"):
            sources.append(a)
        else:
            front.append(a)
        i += 1
    if mode is None or out is None or len(sources) != 1 or len(targets) > 1:
        passthrough(argv)
    arch = targets[0] if targets else "sm_75"
    if not arch.startswith("sm_"):
        passthrough(argv)
    number = arch[3:]
    bindir = Path(REAL).resolve().parent
    work = Path(tempfile.mkdtemp(prefix="nvcc-split-"))
    try:
        stem = Path(sources[0]).stem
        ptx = work / f"{stem}.ptx"
        subprocess.run([REAL, "-ptx", *front, f"-arch=compute_{number}", sources[0], "-o", str(ptx)], check=True)
        relocatable, linked = work / "relocatable.cubin", work / "linked.cubin"
        subprocess.run([str(bindir / "ptxas"), f"-arch={arch}", "-m64", "-c", f"--split-compile={JOBS}", *ptxas,
                        str(ptx), "-o", str(relocatable)], check=True)
        linking = subprocess.run([str(bindir / "nvlink"), f"-arch={arch}", str(relocatable), "-o", str(linked)],
                                 capture_output=True, text=True)
        sys.stderr.write(linking.stderr)
        if linking.returncode:
            return linking.returncode
        reasons = guard(ptx, linking.stderr)
        if reasons:
            why = f"{sources[0]}: the split build cannot size this kernel's stack: " + "; ".join(reasons)
            if os.environ.get("TENSOR_SPLIT_FALLBACK") != "1":
                print(why + ". Remove the construct, or set TENSOR_SPLIT_FALLBACK=1 to build it the one-step way.",
                      file=sys.stderr, flush=True)
                return 3
            print(why + "; building it the one-step way (TENSOR_SPLIT_FALLBACK=1).", file=sys.stderr, flush=True)
            shutil.rmtree(work, ignore_errors=True)
            return subprocess.run([REAL, *argv]).returncode
        if mode == "cubin":
            shutil.copyfile(linked, out)
        else:
            subprocess.run([str(bindir / "fatbinary"), f"--create={out}", "-64",
                            f"--image3=kind=elf,sm={number},file={linked}"], check=True)
        if keep or keep_dir:
            d = Path(keep_dir or ".")
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ptx, d / ptx.name)
    except subprocess.CalledProcessError as e:
        return e.returncode or 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
