"""Step 44 - Figure 14, the synthetic validation of Proposition 1."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})
D = json.load(open("work/synth.json"))
rows, sw, cfg, S = D["grid"], D["swing"], D["configs"], D["summary"]
pis = np.array([r["pi"] for r in rows])
fams = list(sw.keys())
cols = plt.cm.viridis(np.linspace(0.08, 0.88, len(fams)))

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55))


def tag(ax, s):
    ax.text(-0.19, 1.07, s, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom")


# ---- (a) specificity against composition, N1 solid / N2 dashed
ax = axes[0]
for c, f in zip(cols, fams):
    ax.plot(pis, [r[f"n1_spec_{f}"] for r in rows], "-", color=c, lw=1.3, ms=2.6,
            marker="o")
    ax.plot(pis, [r[f"n2_spec_{f}"] for r in rows], "--", color=c, lw=1.1)
ax.axvline(0.75, color="0.55", ls=":", lw=0.9)
ax.text(0.745, 1.02, "training\ncomposition", fontsize=5.8, ha="right",
        color="0.35", va="top")
ax.set_xlabel("positive-class proportion of the batch, $\pi$")
ax.set_ylabel("specificity on the fixed set")
ax.set_title("Seven families, identical specimens", fontsize=7.8)
ax.set_ylim(-0.04, 1.06)
ax.legend(handles=[Line2D([], [], color="0.25", ls="-", lw=1.3,
                          label="N1 cohort-wise z-score"),
                   Line2D([], [], color="0.25", ls="--", lw=1.1,
                          label="N2 within-sample rank")],
          frameon=True, framealpha=0.92, edgecolor="none", facecolor="white",
          loc="lower right", handlelength=1.8, borderpad=0.4)

# ---- (b) observed vs predicted score curve
ax = axes[1]
obs = np.array([r["s_obs"] for r in rows])
pred = np.array([r["s_pred"] for r in rows])
ax.plot(pis, obs, "o-", color="#1b3b6f", lw=1.4, ms=3.4, label="observed")
ax.plot(pis, pred, "s--", color="#c0392b", lw=1.3, ms=3.0,
        label="predicted, $s_0-\pi\Delta$")
ax.set_xlabel("positive-class proportion of the batch, $\pi$")
ax.set_ylabel("mean score of the fixed set")
ax.set_title("Closed form against observation", fontsize=7.8)
ax.legend(frameon=False, loc="upper right", handlelength=1.8)
ax.text(0.03, 0.06, f"$r$ = {S['r_curve']:.4f}\nMAE = {S['mae_pct_range']:.1f}% of range",
        transform=ax.transAxes, fontsize=6.4, va="bottom")

# ---- (c) predicted vs observed slope across configurations
ax = axes[2]
so = np.array([c2["slope_obs"] for c2 in cfg])
sp = np.array([c2["slope_pred"] for c2 in cfg])
sz = np.array([c2["k"] for c2 in cfg])
sc = ax.scatter(sp, so, s=18, c=[c2["p"] for c2 in cfg], cmap="plasma",
                edgecolor="white", linewidth=0.5, zorder=3)
lo, hi = min(sp.min(), so.min()), max(sp.max(), so.max())
pad = 0.06 * (hi - lo)
ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.55", ls=":", lw=1.0,
        zorder=1)
ax.set_xlim(lo - pad, hi + pad)
ax.set_ylim(lo - pad, hi + pad)
ax.set_xlabel("predicted slope, $-\Delta$")
ax.set_ylabel("observed slope")
ax.set_title("Twelve configurations", fontsize=7.8)
ax.text(0.04, 0.93, f"$r$ = {S['r_configs']:.3f}\nfit slope = {S['regression_slope']:.3f}",
        transform=ax.transAxes, fontsize=6.4, va="top")
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("dimension $p$", fontsize=6.6)
cb.ax.tick_params(labelsize=6)

for a, s in zip(axes, "abc"):
    tag(a, s)
fig.tight_layout(w_pad=1.9)
out = "figs/fig14_synthetic.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print(f"saved {out}")
print(f"  (a) N1 specificity ranges {min(v['n1_range'] for v in sw.values()):.2f}"
      f"-{max(v['n1_range'] for v in sw.values()):.2f}; "
      f"N2 all {max(v['n2_range'] for v in sw.values()):.2f}")
print(f"  (b) r = {S['r_curve']:.4f}, slope ratio {S['ratio']:.3f}")
print(f"  (c) r = {S['r_configs']:.3f}, fit slope {S['regression_slope']:.3f}")
