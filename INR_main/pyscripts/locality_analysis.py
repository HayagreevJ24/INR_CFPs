"""
Read-only locality test for RBF-localized WIRE INRs (imagenette2).
For every hidden connection W[i, j] (presyn j -> postsyn i), measured over N class-balanced train INRs:
  - drift:   E|W - W_prior|               (did fitting move this weight at all?)
  - spread:  std_n(W)                     (does it vary across images?)
  - eta2:    between-class var / total    (is that variation class-related?)
binned by ||mu_i - mu_j|| in the RBF's normalized [-1, 1] coordinates.
"""
import pickle, random, sys
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/hayagjey/Desktop/INR_CFPs"
DB = f"{ROOT}/INR_storage/high_res_INR_db"
PRIOR = f"{ROOT}/INR_main/pyscripts/modules/priorWeights/priorWeights_highres_WIRE_384_5.pth"
OUT = "/home/hayagjey/Desktop/INR_CFPs/INR_main/sample_visualizer/INR/locality_retinal.png"
PER_CLASS = 100
LAYERS, BRANCHES, K = range(1, 6), ["sine", "gauss"], 2

from dataset_generator import DatasetDB
db = pickle.load(open(f"{DB}/active_config_db/dbConfig.pkl", "rb"))
byClass = {c: [] for c in range(K)}
for idx, _, onehot, _ in db["trainArr"]:
    byClass[int(np.argmax(onehot))].append(idx)


for cl in byClass:
    print(cl, byClass[cl])

random.seed(0)
sample = [(i, c) for c in range(K) for i in random.sample(byClass[c], PER_CLASS)]

prior = torch.load(PRIOR, map_location="cpu")
key = lambda l, b: f"_orig_mod.net.{l}.{b}Layer.linear.weight"
P = {(l, b): prior[key(l, b)].double().numpy() for l in LAYERS for b in BRANCHES}
mu = prior["_orig_mod.net.1.RBFKernel.mu"].squeeze().T.double().numpy()  # (d, 2)
dist = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=-1)       # dist[i, j]

S1 = {k: np.zeros((384, 384)) for k in P}; S2 = {k: np.zeros((384, 384)) for k in P}
D = {k: np.zeros((384, 384)) for k in P}
C1 = {k: np.zeros((K, 384, 384)) for k in P}
muCheck = []

def load(item):
    i, c = item
    sd = torch.load(f"{DB}/train_INR_models/{i}_model.pth", map_location="cpu")
    return c, {k: sd[key(*k)].double().numpy() for k in P}, sd["_orig_mod.net.1.RBFKernel.mu"]

with ThreadPoolExecutor(16) as ex:
    for n, (c, W, m) in enumerate(ex.map(load, sample)):
        if n < 20: muCheck.append(torch.equal(m, prior["_orig_mod.net.1.RBFKernel.mu"]))
        for k in P:
            w = W[k] - P[k]; S1[k] += w; S2[k] += w * w; D[k] += np.abs(w); C1[k][c] += w  # deltas from prior: avoids cancellation

N = len(sample)
print(f"N = {N} INRs ({PER_CLASS}/class) | mu identical to prior: {all(muCheck)}")
bins = np.unique(np.round(dist, 4))  # exact grid distances
edges = np.linspace(0, dist.max() + 1e-9, 25)
centers = 0.5 * (edges[1:] + edges[:-1])
which = np.digitize(dist.ravel(), edges) - 1
initStd = (1 / np.sqrt(384)) / np.sqrt(3)
eta2Null = (K - 1) / (N - 1)

res = {}
for k in P:
    mean = S1[k] / N
    var = np.maximum(S2[k] / N - mean ** 2, 0)
    between = ((C1[k] / PER_CLASS - mean) ** 2).mean(0)
    eta2 = np.where(np.sqrt(var) > 1e-6, between / np.maximum(var, 1e-30), np.nan)  # undefined where W never moved
    drift = D[k] / N
    res[k] = {}
    for name, M in [("drift", drift), ("spread", np.sqrt(var)), ("eta2", eta2)]:
        flat = M.ravel()
        res[k][name] = np.array([np.nanmean(flat[which == b]) if np.isfinite(flat[which == b]).any() else np.nan for b in range(len(centers))])
    # near vs far summary: nearest-neighbour shell (incl. self) vs beyond 1.0
    near, far = dist <= 0.15, dist >= 1.0
    print(f"L{k[0]} {k[1]:5s} | drift near {drift[near].mean():.2e} far {drift[far].mean():.2e} ratio {drift[near].mean()/drift[far].mean():6.1f}"
          f" | std near {np.sqrt(var)[near].mean():.2e} far {np.sqrt(var)[far].mean():.2e}"
          f" | eta2 near {np.nanmean(eta2[near]):.3f} far {np.nanmean(eta2[far]) if np.isfinite(eta2[far]).any() else float('nan'):.3f} (far defined: {np.isfinite(eta2[far]).mean():.1%}) (null {eta2Null:.3f})")

np.savez(OUT.replace(".png", ".npz"), centers=centers, **{f"{n}_L{l}_{b}": res[(l, b)][n] for (l, b) in res for n in res[(l, b)]})

# Plot: 3 panels (drift, spread, eta2) x distance; one line per layer (sine branch solid, gauss dashed)
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
titles = {"drift": "Mean |W − W_prior|  (did fitting move it?)",
          "spread": "Std of W across INRs  (does it vary per image?)",
          "eta2": "Between-class share of variance η²  (is it class signal?)"}
for ax, name in zip(axes, ["drift", "spread", "eta2"]):
    for l, col in zip(LAYERS, colors):
        for b, ls in zip(BRANCHES, ["-", "--"]):
            ax.plot(centers, res[(l, b)][name], ls, color=col, lw=2, label=f"layer {l} {b}")
    if name == "eta2":
        ax.axhline(eta2Null, color="#8a8984", lw=1, ls=":"); ax.text(centers[-1], eta2Null, " chance", va="bottom", ha="right", color="#5f5e5a", fontsize=9)
    ax.set_yscale("log" if name != "eta2" else "linear")
    ax.set_title(titles[name], fontsize=11, loc="left")
    ax.set_xlabel("‖μᵢ − μⱼ‖  (normalized coords, grid spans [−1, 1])")
    ax.grid(alpha=0.25, lw=0.5)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].legend(fontsize=8, ncol=2, frameon=False)
fig.suptitle(f"Imagenette2 RBF-WIRE INRs: weight behaviour vs. distance between connected neurons (N={N}, solid = sine, dashed = gauss)", fontsize=12, x=0.01, ha="left")
fig.savefig(OUT, dpi=150)
print("saved", OUT)
