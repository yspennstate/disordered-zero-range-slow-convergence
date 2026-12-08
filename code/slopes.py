"""Local log-log slopes of the gap estimate g(t) in data/sim_runs.txt and data/sim_t1000.txt,
with a delta-method standard error, and a weighted least-squares slope over t >= 100.
Output: data/slopes.txt"""
import math
rows = []
for f in ["data/sim_runs.txt", "data/sim_t1000.txt"]:
    for line in open(f):
        kv = dict(x.split("=") for x in line.split())
        rows.append((float(kv["t"]), float(kv["gap"]), float(kv["se_P0"])))
rows.sort()
out = []
for (t1, g1, s1), (t2, g2, s2) in zip(rows, rows[1:]):
    sl = math.log(g2 / g1) / math.log(t2 / t1)
    se = math.sqrt((s1 / g1) ** 2 + (s2 / g2) ** 2) / math.log(t2 / t1)
    out.append(f"slope of log gap between t={t1:g} and t={t2:g}: {sl:.3f} +- {se:.3f}")
sel = [r for r in rows if r[0] >= 100]
w = [(g / s) ** 2 for _, g, s in sel]
x = [math.log(t) for t, _, _ in sel]
y = [math.log(g) for _, g, _ in sel]
W = sum(w); xb = sum(wi * xi for wi, xi in zip(w, x)) / W; yb = sum(wi * yi for wi, yi in zip(w, y)) / W
sxx = sum(wi * (xi - xb) ** 2 for wi, xi in zip(w, x))
b = sum(wi * (xi - xb) * (yi - yb) for wi, xi, yi in zip(w, x, y)) / sxx
out.append(f"weighted least-squares slope over t >= 100: {b:.3f} +- {1 / math.sqrt(sxx):.3f}")
open("data/slopes.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
