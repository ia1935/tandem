"""A prefill chunk that fails halfway (e.g. CUDA OOM) leaves partial state; State.reset + re-prefill from 0
must equal a clean run.  python -m tests.test_prefill_rollback  (Mac, tiny random model)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from tests.test_vs_hf import build_hf, make_engine  # noqa: E402

hc, m = build_hf()
ids = torch.randint(0, hc.vocab_size, (40,))


def engine():
    return make_engine(hc, m, gpu_ctx=10, page=8)


_, eng, st = engine()
s = st.acquire()
eng.prefill(st, s, ids[:16])
ref = eng.prefill(st, s, ids[16:32])

_, eng2, st2 = engine()
s2 = st2.acquire()
eng2.prefill(st2, s2, ids[:16])
orig, calls = eng2.moe, {"n": 0}


def flaky(L, u):
    calls["n"] += 1
    if calls["n"] == 7:
        raise torch.OutOfMemoryError("injected")
    return orig(L, u)


eng2.moe = flaky
try:
    eng2.prefill(st2, s2, ids[16:32])
    raise SystemExit("injection did not fire")
except torch.OutOfMemoryError:
    pass
eng2.moe = orig
st2.reset(s2)
eng2.prefill(st2, s2, ids[:16])
got = eng2.prefill(st2, s2, ids[16:32])
d = (got - ref).abs().max().item()
print(f"max |logit diff| after rollback = {d:.3e}")
print("PASS" if d == 0 else "FAIL")
