#!/usr/bin/env python3
"""Compile-only probe: compile a program with the pinned MP-SPDZ compiler (flags -M -E ring) while counting every TRUNC_PR (k, m) pair
that the compiler emits, and which Compiler function emitted it.  Does NOT execute anything.  Usage (from ~/MP-SPDZ):
    python3 trunc_compile_probe.py <out.json> compile-args...   e.g.  -M -E ring trunc_probe mul
Patches Compiler.instructions.{trunc_pr_class,vtrunc_pr}.__init__ in-process only (no file of MP-SPDZ is modified)."""
import collections, json, os, sys, traceback
sys.path.insert(0, os.getcwd())
out = sys.argv[1]
sys.argv = ['compile.py'] + sys.argv[2:]
import Compiler.instructions as I
from Compiler.compilerLib import Compiler
counts = collections.Counter()
where = collections.defaultdict(collections.Counter)
def patched(self, *args, **kw):
    # args = (dest, source, k, m) possibly repeated (vectorised varargs)
    a = list(args)
    for i in range(0, len(a) - 3, 4):
        k, m = a[i + 2], a[i + 3]
        if isinstance(k, int) and isinstance(m, int):
            counts[(k, m)] += 1
            fr = [f for f in traceback.extract_stack() if '/Compiler/' in f.filename or 'Programs/Source' in f.filename]
            names = [os.path.basename(f.filename) + ':' + f.name for f in fr
                     if f.name not in ('<module>', 'patched', 'compile_file', 'prep_compile', 'main', 'compilation', 'compile_func', 'wrapper')]
            where[(k, m)][' < '.join(names[-3:][::-1])] += 1
for cls in (I.trunc_pr_class, I.vtrunc_pr):
    o = cls.__init__
    def mk(o):
        def patched2(self, *args, **kw):
            patched(self, *args, **kw)
            return o(self, *args, **kw)
        return patched2
    cls.__init__ = mk(o)
from compile import main
c = Compiler()
main(c)
res = {'args': sys.argv[1:], 'trunc_pr_calls': {f'{k},{m}': v for (k, m), v in sorted(counts.items())},
       'max_k': max([k for k, _ in counts] or [0]),
       'callers': {f'{k},{m}': dict(v.most_common(4)) for (k, m), v in where.items()}}
json.dump(res, open(out, 'w'), indent=1)
print('PROBE', json.dumps(res['trunc_pr_calls']), 'max_k', res['max_k'])
