#!/usr/bin/env python3
"""List what in a kernel's PTX keeps the compiler from sizing its stack:
recursion (a cycle in the call graph, direct or mutual) and indirect calls
(`call` through a register, with a `.callprototype`).

  python3 tensor/scripts/ptx_callgraph.py FILE.ptx [...]

Prints, for each file, every recursive cycle (as function names) with the
entry kernels that reach it, and every function holding an indirect call.
Exit status 1 if any were found. Written on 11 November 2026: the split
build (ptxas -c) miscompiles the recursive Falcon tree sampler when several
lanes of a warp run it, so the
build scripts refuse to compile such PTX as relocatable code.
"""
import re
import subprocess
import sys

FUNC = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*\(?", re.M)
CALL = re.compile(r"\bcall(?:\.uni)?\s+(?:\([^)]*\),\s*)?([\w$]+)\s*,", re.M)


def graph(text):
    funcs, entries, indirect = {}, set(), set()
    marks = [(m.start(), m.group(1), m.group(2)) for m in FUNC.finditer(text)]
    for k, (at, kind, name) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(text)
        body = text[at:end]
        if "{" not in body:  # a forward declaration
            continue
        if kind == "entry":
            entries.add(name)
        callees = funcs.setdefault(name, set())
        for c in CALL.finditer(body):
            callees.add(c.group(1))
        if ".callprototype" in body or "prototype_" in body:
            indirect.add(name)
    return funcs, entries, indirect


def cycles(funcs):
    index, low, stack, on, out, n = {}, {}, [], set(), [], [0]
    sys.setrecursionlimit(100000)
    def visit(v):
        index[v] = low[v] = n[0]; n[0] += 1; stack.append(v); on.add(v)
        for w in funcs.get(v, ()):
            if w not in funcs:
                continue
            if w not in index:
                visit(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop(); on.discard(w); comp.append(w)
                if w == v:
                    break
            if len(comp) > 1 or v in funcs.get(v, ()):
                out.append(sorted(comp))
    for v in funcs:
        if v not in index:
            visit(v)
    return out


def reaches(funcs, start, targets):
    seen, todo = set(), [start]
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        todo += [w for w in funcs.get(v, ()) if w in funcs]
    return bool(seen & targets)


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
        return [re.sub(r"_INTERNAL_\w+?::", "", o) for o in out[:len(names)]]
    except OSError:
        return list(names)


def unsized(text):
    """Reasons a split (relocatable) build of this PTX is refused: each recursive
    cycle and each function holding an indirect call. Empty when there is none."""
    funcs, entries, indirect = graph(text)
    out = [f"recursion: {', '.join(demangle(c))}" for c in cycles(funcs)]
    out += [f"indirect call in {demangle([f])[0]}" for f in sorted(indirect)]
    return out


STACK_WARNING = "cannot be statically determined"


def guard(ptx_path, nvlink_stderr=None):
    """The split build's guard: the PTX's call graph, and nvlink's own word on the
    stack (it warns, and records a stack of 0, for any kernel whose stack it cannot
    size). Returns the reasons to refuse; empty means the split build may be used."""
    reasons = unsized(open(ptx_path).read())
    if nvlink_stderr:
        reasons += [l.strip() for l in nvlink_stderr.splitlines() if STACK_WARNING in l]
    return list(dict.fromkeys(reasons))


def main():
    found = 0
    for path in sys.argv[1:]:
        funcs, entries, indirect = graph(open(path).read())
        cyc = cycles(funcs)
        print(f"{path}: {len(funcs)} functions, {len(entries)} kernels")
        for comp in cyc:
            found += 1
            via = sorted(e for e in entries if reaches(funcs, e, set(comp)))
            print(f"  recursion: {', '.join(demangle(comp))}")
            print(f"    reached from: {', '.join(via) if via else 'no kernel'}")
        for f in sorted(indirect):
            found += 1
            print(f"  indirect call in: {demangle([f])[0]}")
        if not cyc and not indirect:
            print("  none")
    raise SystemExit(1 if found else 0)


if __name__ == "__main__":
    main()
