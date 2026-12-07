#!/usr/bin/env python3
"""Plaintext (float, NOT MPC) magnitude profile of the quantities that the secure FF programs truncate, for variants A and B (seed 42,
profile full).  Hooks R.forward_layer / R.layer_gradients in-process (read-only reuse of scripts/reference/*).  Output: JSON.
usage: trunc_range_profile.py <variant A|B> <out.json>"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "reference")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import ff_matched_reference as R
import ff_codesign_reference as C

var, out = sys.argv[1], sys.argv[2]
S = dict(z_n=0, z_abs=0.0, z_max=0.0, z_sq=0.0, dW_n=0, dW_abs=0.0, dW_max=0.0, g_n=0, g_abs=0.0, g_max=0.0)
fl, lg = R.forward_layer, R.layer_gradients
def fl2(x, W, b):
    z, h = fl(x, W, b)
    a = np.abs(z); S['z_n'] += a.size; S['z_abs'] += float(a.sum()); S['z_max'] = max(S['z_max'], float(a.max()))
    g = (h * h).sum(axis=1); S['g_n'] += g.size; S['g_abs'] += float(g.sum()); S['g_max'] = max(S['g_max'], float(g.max()))
    return z, h
def lg2(*a, **k):
    r = lg(*a, **k); d = np.abs(r[3]); S['dW_n'] += d.size; S['dW_abs'] += float(d.sum()); S['dW_max'] = max(S['dW_max'], float(d.max()))
    return r
R.forward_layer = fl2; R.layer_gradients = lg2
data = R.make_data("full")
res = C.run_variant(var, 42, data, "full", representation="folded")
S.update(variant=var, mean_abs_z=S['z_abs'] / S['z_n'], mean_abs_dW=S['dW_abs'] / S['dW_n'], mean_goodness=S['g_abs'] / S['g_n'],
         test_correct=res['test_correct'], best_epoch=res['best_epoch'])
json.dump(S, open(out, 'w'), indent=1); print(json.dumps(S, indent=1))
