"""Mutation check: each deliberate bug must make tests.test_vs_hf fail.  .venv/bin/python tests/check_sensitivity.py"""
import sys; sys.path.insert(0,'.')
import tests.test_vs_hf as t, inkling.model as M, inkling.attention as A
import torch
orig_conv, orig_near = M.static_conv, A.near_bias
# mutation 1: messages ignored in pass 2/3
o = M.Model.visit
def nomsg(self, st, batch, v, x, B, messages): return o(self, st, batch, v, x, B, None)
M.Model.visit = nomsg; print("no-messages:", t.run(T=24, chunk=5, prefill=10)); M.Model.visit = o
# mutation 2: relative bias off-by-one
def nb(rel_g, q_pos, k_pos, window, g): return orig_near(rel_g, q_pos + 1, k_pos + 1, window, g) if False else orig_near(rel_g, q_pos, k_pos - 1, window, g)
A.near_bias = nb; print("bias shift:", t.run(T=24, chunk=5, prefill=10)); A.near_bias = orig_near
# mutation 3: tails not kept across chunks
def sc(x, w, tail): tail.zero_(); return orig_conv(x, w, tail)
M.static_conv = sc; print("conv tail reset:", t.run(T=24, chunk=5, prefill=10)); M.static_conv = orig_conv
