"""Paper 1 - figure 12: null, benchmark, mechanism."""
import json, warnings, numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GREEN, RED = "#2C6E9B", "#E1812C", "#3A923A", "#C03D3E"
PURPLE, GREY = "#7B6FB0", "#8C8C8C"
S = json.load(open("work/strengthen.json"))
null = np.load("work/null_dist.npz")["null"]

fig = plt.figure(figsize=(7.4, 2.7))
gs = fig.add_gridspec(1, 3, wspace=0.46, width_ratios=[1.1, 1.15, 1])

ax = fig.add_subplot(gs[0, 0])
ax.text(-0.17, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
ax.hist(null, bins=34, color=GREY, alpha=0.85, edgecolor="white", lw=0.4)
ax.axvline(S["auc_ours"], color=RED, lw=2.0)
ax.axvline(S["null_p95"], color="k", ls="--", lw=1.0)
ax.annotate(f"derived panel\n{S['auc_ours']:.3f}\np = {S['p_vs_random']:.3f}",
            (S["auc_ours"], ax.get_ylim()[1] * 0.78), fontsize=5.4, ha="right",
            xytext=(-5, 0), textcoords="offset points", color=RED, fontweight="bold")
ax.annotate("random 95th", (S["null_p95"], ax.get_ylim()[1] * 0.35), fontsize=5.0,
            ha="right", xytext=(-3, 0), textcoords="offset points")
ax.set_xlabel("Pooled external AUROC"); ax.set_ylabel(f"Random panels (n = {S['n_null']})")
ax.set_title("Against a random-panel null", fontsize=7.4)

ax = fig.add_subplot(gs[0, 1])
ax.text(-0.17, 1.06, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
B = S["benchmark"]
ks = [k for k in B if k != "Derived panel"] + ["Derived panel"]
x = np.arange(len(ks))
cols = [ORANGE] * (len(ks) - 1) + [BLUE]
ax.bar(x - 0.2, [B[k]["auc"] for k in ks], width=0.38, color=cols, label="N2 contrast")
ax.bar(x + 0.2, [B[k]["auc_n1"] for k in ks], width=0.38, color=[c + "77" for c in cols],
       label="N1 absolute")
ax.axhline(S["null_mean"], color=GREY, lw=1.0)
ax.axhline(S["null_p95"], color=RED, ls="--", lw=1.0)
ax.set_xticks(x)
ax.set_xticklabels([k.replace(" / ", "/\n").replace(" markers", "\nmarkers")
                    .replace("Gastric differentiation", "Gastric\ndifferentiation")
                    .replace("Derived panel", "Derived\npanel") for k in ks], fontsize=4.8)
ax.set_ylim(0.45, 1.02); ax.set_ylabel("Pooled external AUROC")
ax.set_title("Against published gene sets", fontsize=7.4)
ax.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="N2 rank"),
                   Line2D([], [], color=BLUE + "77", lw=4, label="N1 z-score"),
                   Line2D([], [], color=GREY, lw=1.2, label="random mean"),
                   Line2D([], [], color=RED, lw=1.2, ls="--", label="random 95th")],
          frameon=False, fontsize=4.6, loc="lower left", handlelength=1.2)

ax = fig.add_subplot(gs[0, 2])
ax.text(-0.17, 1.06, "c", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
sw = S["mechanism_sweep"]
px = np.array([s["dist"] for s in sw]); py = np.array([s["gain"] for s in sw])
ax.scatter(px, py, s=34, c=PURPLE, lw=0, zorder=4)
xs = np.linspace(0, px.max() * 1.08, 50)
ax.plot(xs, S["mech_slope"] * xs + S["mech_intercept"], ls="--", lw=1.1, c=GREY)
ax.axhline(0, lw=0.8, c="k")
ax.set_xlabel("|batch tumour fraction \u2212 training|")
ax.set_ylabel("Specificity gained by N2")
ax.set_title(f"Mechanism (r = {S['mech_pearson'][0]:.3f}, p = {S['mech_pearson'][1]:.4f})",
             fontsize=6.8)
fig.savefig("figs/fig12_strength.png", dpi=300, bbox_inches="tight", facecolor="white")
print("wrote figs/fig12_strength.png")
