#!/usr/bin/env python3
"""The front end of the split build (`nvcc -ptx`), behind a cache keyed on its input.

`nvcc -ptx` is two steps, which `nvcc --dryrun` prints: gcc -E (under a
second for the runtime) and cicc (the C++ front end and NVVM: 22 minutes for
the runtime on an A100, one thread).
`ptx()` runs those same two commands itself. Before cicc it hashes what cicc
reads: the preprocessed source (every header already expanded into it), the
cicc command line (with nvcc's per-run temporary file names taken out) and the
compiler's version. If the cache holds PTX under that hash it is copied to the
output and cicc does not run; otherwise cicc runs and its PTX is stored.

So the key changes when anything cicc sees changes: any included header, any
-D or -I, the source's path (which cicc folds into the `_INTERNAL_` names of
static functions) or the toolkit. A change that the preprocessor removes (a
comment, an `#if` branch not taken) leaves the key alone and costs one gcc -E.
With no cache directory, kernel_build.py runs `nvcc -ptx` as before.

The cache is plain files, `<sha256>.ptx`, written through a temporary name and
renamed, so concurrent builds may share one directory. Nothing evicts entries:
the runtime's PTX is 88 MB, so point it at a disk with room and delete it when
done (`rm -rf DIR`).
"""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

TMPNAME = re.compile(r"tmpxft_[0-9a-f]+_[0-9a-f]+-")


def dryrun(command):
    """nvcc's own steps for `command`: (environment, [shell commands])."""
    out = subprocess.run([str(command[0]), "--dryrun", *map(str, command[1:])], capture_output=True, text=True)
    if out.returncode:
        sys.stderr.write(out.stderr)
        raise SystemExit("nvcc --dryrun failed")
    env, steps = {}, []
    for line in out.stderr.splitlines():
        if not line.startswith("#$ "):
            continue
        body = line[3:]
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", body)
        if m:
            env[m.group(1)] = m.group(2).strip().strip('"')
        else:
            steps.append(body)
    return env, steps


def ptx(nvcc, args, source, out, cache, verbose=False):
    """Write the PTX of `nvcc -ptx ARGS SOURCE -o OUT`, from `cache` when it holds it."""
    command = [nvcc, "-ptx", *args, source, "-o", out]
    env, steps = dryrun(command)
    if len(steps) != 2 or not steps[0].startswith("gcc ") or not steps[1].startswith('"$CICC_PATH/cicc"'):
        raise SystemExit(f"front-end cache: unexpected nvcc steps {[s[:24] for s in steps]}; build without --front-cache")
    shell_env = dict(os.environ, **{k: env[k] for k in ("PATH", "LD_LIBRARY_PATH", "CICC_PATH", "NVVMIR_LIBRARY_DIR") if k in env})
    work = Path(tempfile.mkdtemp(prefix="front-cache-"))
    try:
        tmp = os.environ.get("TMPDIR", "/tmp").rstrip("/") + "/tmpxft_"
        gcc, cicc = (s.replace(tmp, f"{work}/tmpxft_") for s in steps)
        if verbose:
            print("+", gcc, file=sys.stderr, flush=True)
        if subprocess.run(["bash", "-c", gcc], env=shell_env).returncode:
            raise SystemExit(1)  # a source error: gcc has printed it, as nvcc would
        ii = next(work.glob("*.cpp1.ii"))
        version = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout
        h = hashlib.sha256()
        for part in (b"front-cache v1\n", version.encode(), b"\n",
                     TMPNAME.sub("tmpxft-", cicc.replace(str(work), "WORK").replace(str(out), "OUT")).encode(), b"\n"):
            h.update(part)
        with open(ii, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        key = h.hexdigest()
        cache = Path(cache)
        hit = cache / f"{key}.ptx"
        if hit.is_file():
            shutil.copyfile(hit, out)
            print(f"front-end cache: hit {key[:16]} ({source})", file=sys.stderr, flush=True)
            return True
        if verbose:
            print("+", cicc, file=sys.stderr, flush=True)
        if subprocess.run(["bash", "-c", cicc], env=shell_env).returncode:
            raise SystemExit(f"cicc failed: {source}")
        cache.mkdir(parents=True, exist_ok=True)
        part = cache / f".{key}.{os.getpid()}.part"
        shutil.copyfile(out, part)
        os.replace(part, hit)
        print(f"front-end cache: stored {key[:16]} ({source})", file=sys.stderr, flush=True)
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cubin(nvcc, args, ptx_path, linked, cache, build, source):
    """The linked cubin of `ptx_path` (ptxas -c, nvlink with `args`), from `cache` when it holds it.

    `build()` makes `linked` and returns nvlink's messages; they are stored
    beside the cubin, because the split build's guard reads them.
    """
    version = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout
    h = hashlib.sha256()
    for part in (b"back-end cache v1\n", version.encode(), b"\n", "\0".join(args).encode(), b"\n"):
        h.update(part)
    with open(ptx_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    key = h.hexdigest()
    cache = Path(cache)
    hit, log = cache / f"{key}.cubin", cache / f"{key}.nvlink.txt"
    if hit.is_file() and log.is_file():
        shutil.copyfile(hit, linked)
        print(f"back-end cache: hit {key[:16]} ({source})", file=sys.stderr, flush=True)
        return log.read_text()
    text = build()
    cache.mkdir(parents=True, exist_ok=True)
    for src, dst, data in ((linked, hit, None), (None, log, text)):
        part = cache / f".{dst.name}.{os.getpid()}.part"
        if src:
            shutil.copyfile(src, part)
        else:
            part.write_text(data)
        os.replace(part, dst)
    print(f"back-end cache: stored {key[:16]} ({source})", file=sys.stderr, flush=True)
    return text
