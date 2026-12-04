"""Generate random INT8/INT16 MLP weights (.mem), an input vector, and the golden output
using the exact dense_layer.v arithmetic. Usage: python gen_mlp_vectors.py <outdir>"""
import sys, random
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "."); out.mkdir(parents=True, exist_ok=True)
random.seed(7)
DIMS = [8, 32, 16, 3]; SHIFT = [8, 8, 8]; RELU = [1, 1, 0]
A_MAX, A_MIN = (1 << 15) - 1, -(1 << 15)

def hx(v, bits): return format(v & ((1 << bits) - 1), f"0{bits // 4}x")

x = [random.randint(-1500, 1500) for _ in range(DIMS[0])]
(out / "x.mem").write_text("\n".join(hx(v, 32) for v in x) + "\n")
act = [max(A_MIN, min(A_MAX, v)) for v in x]
for l in range(3):
    n_in, n_out = DIMS[l], DIMS[l + 1]
    W = [[random.randint(-60, 60) for _ in range(n_in)] for _ in range(n_out)]
    B = [random.randint(-4000, 4000) for _ in range(n_out)]
    (out / f"layer_{l}_weight.mem").write_text("\n".join(hx(w, 8) for r in W for w in r) + "\n")
    (out / f"layer_{l}_bias.mem").write_text("\n".join(hx(b, 32) for b in B) + "\n")
    nxt = []
    for o in range(n_out):
        acc = B[o] + sum(a * w for a, w in zip(act, W[o]))
        y = (acc + (1 << (SHIFT[l] - 1))) >> SHIFT[l]
        if RELU[l] and y < 0: y = 0
        nxt.append(max(A_MIN, min(A_MAX, y)))
    act = nxt
order = sorted(range(3), key=lambda i: (-act[i], i))
cls = max(range(3), key=lambda i: (act[i], -i))
s = sorted(act, reverse=True)
(out / "expected.mem").write_text(f"{cls:x}\n{s[0] - s[1]:x}\n")
print("logits", act, "cls", cls, "margin", s[0] - s[1])
