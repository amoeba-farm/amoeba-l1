#!/usr/bin/env python3
"""vm_vram.py BUNDLE|SINK_CUBIN [--banks N] [-D NAME=VALUE ...]: Worm VM v2's static VRAM in one market's sink module
(docs/worm.md), from a TC_WORM_VM=1 build's sink cubin
(BUNDLE/bin/sink-private-fast-commit-3060.cubin). Run on the card box after the build; no GPU, no CUDA tools.

1. The cubin's device globals: its ELF symbol table (what `cuobjdump -elf` or `nm` list), read here directly. Every
   global whose name holds `worm_vm` (worm/worm_vm_auth.cuh: the blob arena, the scalar and grid Work, the tick record,
   the prepared tick, the carry scratch, the timing ring, their words) with its size: allocated at cuModuleLoad.
2. The bank's share of the state banks: sizeof(coreb::Bank) x the compiled state-bank count. The Bank lives inside
   every State the module holds, so its size is not a symbol: a host probe compiles the sink's own coreb headers (g++,
   TC_WORM_VM_HOST_ONLY, as worm_vm_carry_check.sh) with the sink's VM defines (auth.cuh: TC_WORM_VM_STATE_BYTES
   80 x 16 KiB; -D adds more, e.g. what EXTRA_SINK_FLAGS gave the build, which is read too). The probe's
   CarryScratch must equal the cubin's worm_vm_carry_scratch, so the host layout is the device's. The bank count:
   the cubin's live_state_extra holds LIVE_STATE_BANKS - 2 pointers (one when the count is 2 or 3; the sink compiles 3
   at the 100k profile, 10 otherwise, never 2: read as 3), or --banks.
Prints the globals, then one JSON line `vm_vram`: MiB per market module (globals + banks), and the whole module's
static globals for scale. Not counted: runtime allocations (a background checkpoint's snapshot holds one more State, so
one more Bank, per snapshot buffer)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent                      # tensor/worm
COREB = HERE.parent / 'tests/testnet/cb/pinned/sink/crates/tensor-gpu/worm_vm/coreb/coreb.cuh'
SINK_DEFINES = {'TC_WORM_VM_STATE_BYTES': str(80 * 16384)}  # pinned/sink/.../protocol/auth.cuh, before coreb.cuh
MIB = 1 << 20


def symbols(path):
    """[(name, size, section)] of an ELF64 little-endian file's symbol table (a cubin)."""
    d = Path(path).read_bytes()
    if d[:4] != b'\x7fELF' or d[4] != 2 or d[5] != 1:
        raise ValueError(f'{path}: not a 64-bit little-endian ELF file')
    shoff, = struct.unpack_from('<Q', d, 40)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', d, 58)
    secs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * shentsize) for i in range(shnum)]

    def text(table, at):
        start = secs[table][4] + at
        return d[start:d.index(b'\0', start)].decode()
    names = [text(shstrndx, s[0]) for s in secs]
    out = []
    for s in secs:
        if s[1] != 2:            # SHT_SYMTAB
            continue
        for i in range(s[5] // 24):
            st_name, _, _, shndx, _, size = struct.unpack_from('<IBBHQQ', d, s[4] + i * 24)
            if 0 < shndx < len(names):
                out.append((text(s[6], st_name), size, names[shndx]))
    return out


def demangled(names):
    tool = shutil.which('cu++filt') or shutil.which('c++filt')
    if not tool:
        return list(names)
    run = subprocess.run([tool], input='\n'.join(names) + '\n', capture_output=True, text=True)
    out = run.stdout.splitlines()
    return out if run.returncode == 0 and len(out) == len(names) else list(names)


def probe(defines):
    """sizeof(Bank) and sizeof(CarryScratch) as the sink's coreb headers lay them out with these defines."""
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / 'probe.cpp', Path(tmp) / 'probe'
        src.write_text(f'#include <cstdio>\n#include "{COREB}"\nint main() {{ using namespace tc_worm::coreb; '
                       'std::printf("%zu %zu\\n", sizeof(Bank), sizeof(CarryScratch)); }\n')
        flags = [f'-D{k}={v}' for k, v in defines.items()]
        subprocess.run(['g++', '-std=c++17', '-O0', '-DTC_WORM_VM_HOST_ONLY=1', *flags, '-x', 'c++', str(src),
                        '-o', str(exe)], check=True)
        bank, carry = map(int, subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split())
    return bank, carry


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('path', help='a bundle (its bin/sink-private-fast-commit-3060.cubin) or the sink cubin')
    ap.add_argument('--banks', type=int, help="the compiled state-bank count (default: from the cubin)")
    ap.add_argument('-D', dest='define', action='append', default=[], metavar='NAME=VALUE',
                    help='a VM define the build gave the sink (TC_WORM_VM_*)')
    args = ap.parse_args()
    cubin = Path(args.path)
    if cubin.is_dir():
        cubin = cubin / 'bin' / 'sink-private-fast-commit-3060.cubin'
    syms = symbols(cubin)
    globals_ = [(n, size) for n, size, sec in syms if sec.startswith('.nv.global') and size]
    names = demangled([n for n, _ in globals_])
    by = {}
    for full, (_, size) in zip(names, globals_):
        by[full] = by.get(full, 0) + size
    vm = {n: s for n, s in sorted(by.items(), key=lambda kv: -kv[1]) if 'worm_vm' in n}
    if not vm:
        sys.exit(f'{cubin}: no worm_vm globals (not a TC_WORM_VM=1 sink)')
    defines = dict(SINK_DEFINES)
    for token in os.environ.get('EXTRA_SINK_FLAGS', '').split() + ['-D' + d for d in args.define]:
        if token.startswith('-DTC_WORM_VM_'):
            k, _, v = token[2:].partition('=')
            defines[k] = v or '1'
    bank, carry = probe(defines)
    carry_device = next((s for n, s in vm.items() if 'worm_vm_carry_scratch' in n), None)
    extra = next((s for n, s in by.items() if n.split('::')[-1] == 'live_state_extra'), None)
    banks = args.banks or (extra // 8 + 2 if extra and extra // 8 >= 2 else 3)
    vm_bytes = sum(vm.values())
    for n, s in vm.items():
        print(f'{s:>14,} B {s / MIB:>9.3f} MiB  {n}')
    print(f'{bank * banks:>14,} B {bank * banks / MIB:>9.3f} MiB  the Bank in {banks} state banks ({bank:,} B each)')
    total = vm_bytes + bank * banks
    print(json.dumps(dict(vm_vram=dict(
        cubin=str(cubin), globals={n.split('::')[-1]: s for n, s in vm.items()}, globals_mib=round(vm_bytes / MIB, 3),
        bank_bytes=bank, banks=banks, banks_from='--banks' if args.banks else f'live_state_extra {extra} B',
        banks_mib=round(bank * banks / MIB, 3), per_market_mib=round(total / MIB, 3),
        module_globals_mib=round(sum(by.values()) / MIB, 1), defines=defines,
        layout_check=dict(carry_scratch_host=carry, carry_scratch_device=carry_device,
                          same=carry == carry_device))), sort_keys=True))
    if carry != carry_device:
        sys.exit('the host probe does not lay out coreb as the cubin does: sizeof(Bank) is unverified')


if __name__ == '__main__':
    main()
