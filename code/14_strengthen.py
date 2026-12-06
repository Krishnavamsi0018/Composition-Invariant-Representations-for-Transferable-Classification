"""Paper 1, step 14 - three analyses that establish the panel and the representation
against external standards rather than only against themselves.

  1. NULL. Does an eight-gene panel chosen by our procedure beat eight genes chosen at
     random, scored identically? Methylation and expression are structured enough that
     almost any panel carries some signal, so a bare AUROC against no null is weak.
  2. BENCHMARK. Does it beat gene sets already published for gastric cancer?
  3. MECHANISM. The composition-invariant representation is claimed to work by removing a
     dependence on batch case mix. If that is the mechanism, its advantage over the
     conventional representation must scale with how far a cohort's case mix sits from
     the training cohort's.
"""
import json, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

W, SEED = "work", 42
EXT = ["GSE54129", "GSE13911", "GSE79973"]
raw = np.load(f"{W}/detect_raw.npz", allow_pickle=True)
dz = np.load(f"{W}/detect_matrices.npz", allow_pickle=True)
rb = json.load(open(f"{W}/robust_results.json"))
panel = json.load(open(f"{W}/panel.json"))["panel"]
genes = [str(g) for g in dz["genes"]]
gi = {g: i for i, g in enumerate(genes)}
ytr = dz["ytr"].astype(int)
Xtr_raw = raw["Xtr"].astype(np.float64)
Xe_raw = {g: raw[f"X_{g}"].astype(np.float64) for g in EXT}
ye = {g: dz[f"y_{g}"].astype(int) for g in EXT}
print(f"{len(genes):,} genes | discovery {Xtr_raw.shape} | panel {len(panel)}", flush=True)


def rank_norm(X):
    return np.apply_along_axis(stats.rankdata, 1, X) / X.shape[1]


# N2 representation: within-sample rank, then frozen discovery standardisation
Rtr = rank_norm(Xtr_raw)
Re = {g: rank_norm(Xe_raw[g]) for g in EXT}
mu, sd = Rtr.mean(0), Rtr.std(0)
sd[sd < 1e-9] = 1e-9
Ztr = (Rtr - mu) / sd
Ze = {g: (Re[g] - mu) / sd for g in EXT}
# N1 representation: cohort-wise z-score, as conventionally applied
N1tr = dz["Xtr"].astype(np.float64)
N1e = {g: dz[f"X_{g}"].astype(np.float64) for g in EXT}

bp = rb["results"]["N2_sample_rank"]["Gradient Boosting"]["best_params"]
bp1 = rb["results"]["N1_cohort_zscore"]["Gradient Boosting"]["best_params"]


def mk(p):
    return GradientBoostingClassifier(random_state=SEED, n_estimators=int(p["n_estimators"]),
                                      learning_rate=float(p["learning_rate"]),
                                      max_depth=int(p["max_depth"]))


def pooled_auc(idx, rep="N2"):
    if rep == "N2":
        m = mk(bp).fit(Ztr[:, idx], ytr)
        p = np.concatenate([m.predict_proba(Ze[g][:, idx])[:, 1] for g in EXT])
    else:
        m = mk(bp1).fit(N1tr[:, idx], ytr)
        p = np.concatenate([m.predict_proba(N1e[g][:, idx])[:, 1] for g in EXT])
    y = np.concatenate([ye[g] for g in EXT])
    return float(roc_auc_score(y, p)), m


pidx = [gi[g] for g in panel]
auc_ours, _ = pooled_auc(pidx)
auc_ours_n1, _ = pooled_auc(pidx, "N1")
print(f"\nour panel: pooled external AUROC {auc_ours:.3f} (N2), {auc_ours_n1:.3f} (N1)",
      flush=True)

# ---------------------------------------------------------------- 1. random null
print("\n1. RANDOM-PANEL NULL (500 panels of the same size)", flush=True)
rng = np.random.default_rng(SEED)
null = []
for b in range(500):
    idx = rng.choice(len(genes), len(panel), replace=False)
    a, _ = pooled_auc(idx)
    null.append(max(a, 1 - a))
    if (b + 1) % 100 == 0:
        print(f"   {b+1}/500", flush=True)
null = np.array(null)
p_null = float((np.sum(null >= auc_ours) + 1) / (len(null) + 1))
print(f"   random mean {null.mean():.3f}, 95th pct {np.percentile(null,95):.3f}, "
      f"max {null.max():.3f}")
print(f"   our panel {auc_ours:.3f}  ->  p = {p_null:.4f}", flush=True)

# ---------------------------------------------------------------- 2. literature benchmark
LIT = {
    "Gastric cancer markers": ["CDH1", "RUNX3", "TP53", "ERBB2", "MET", "FGFR2", "KRAS",
                               "CCNE1", "MYC", "VEGFA", "PTGS2", "MMP7", "MMP9", "SPP1"],
    "EMT / stromal": ["VIM", "FN1", "SPARC", "THBS2", "COL1A1", "COL1A2", "COL3A1",
                      "TIMP1", "INHBA", "SERPINE1"],
    "Gastric differentiation": ["TFF1", "TFF2", "GKN1", "GKN2", "ATP4A", "ATP4B", "PGA5",
                                "PGC", "LIPF", "GIF"],
}
print("\n2. BENCHMARK AGAINST PUBLISHED GENE SETS", flush=True)
bench = {}
for nm, gs in LIT.items():
    idx = [gi[g] for g in gs if g in gi]
    if len(idx) < 4:
        continue
    a, _ = pooled_auc(idx)
    a1, _ = pooled_auc(idx, "N1")
    pv = float((np.sum(null >= a) + 1) / (len(null) + 1))
    bench[nm] = dict(n=len(idx), auc=a, auc_n1=a1, p_vs_random=pv,
                     genes=[g for g in gs if g in gi])
    print(f"   {nm:26s} {len(idx):2d} genes  AUROC {a:.3f} (N2)  {a1:.3f} (N1)  "
          f"p vs random {pv:.3f}")
bench["Derived panel"] = dict(n=len(panel), auc=auc_ours, auc_n1=auc_ours_n1,
                              p_vs_random=p_null, genes=panel)
print(f"   {'Derived panel (ours)':26s} {len(panel):2d} genes  AUROC {auc_ours:.3f} (N2)  "
      f"{auc_ours_n1:.3f} (N1)  p vs random {p_null:.3f}", flush=True)

# ---------------------------------------------------------------- 3. mechanism
print("\n3. MECHANISM: does the N2 advantage scale with case-mix distance?", flush=True)
tr_frac = float((ytr == 1).mean())
pts = []
for g in EXT:
    f = float((ye[g] == 1).mean())
    m2 = mk(bp).fit(Ztr[:, pidx], ytr)
    m1 = mk(bp1).fit(N1tr[:, pidx], ytr)
    p2 = m2.predict_proba(Ze[g][:, pidx])[:, 1]
    p1 = m1.predict_proba(N1e[g][:, pidx])[:, 1]
    yh2, yh1 = (p2 >= 0.5).astype(int), (p1 >= 0.5).astype(int)
    sp2 = float(((yh2 == 0) & (ye[g] == 0)).sum() / max((ye[g] == 0).sum(), 1))
    sp1 = float(((yh1 == 0) & (ye[g] == 0)).sum() / max((ye[g] == 0).sum(), 1))
    pts.append(dict(cohort=g, tumour_frac=f, dist=abs(f - tr_frac),
                    sp_n1=sp1, sp_n2=sp2, gain=sp2 - sp1))
    print(f"   {g:10s} tumour {f:.2f}  |mix - train| {abs(f-tr_frac):.2f}  "
          f"Sp N1 {sp1:.2f} -> N2 {sp2:.2f}  gain {sp2-sp1:+.2f}")
# also use the synthetic case-mix sweep, which gives many more points
fr = rb["fracs"]
sweep = []
for f in fr:
    s1 = rb["case_mix"]["N1_cohort_zscore"][str(f)]["sp"][0]
    s2 = rb["case_mix"]["N2_sample_rank"][str(f)]["sp"][0]
    sweep.append(dict(frac=float(f), dist=abs(float(f) - tr_frac),
                      sp_n1=s1, sp_n2=s2, gain=s2 - s1))
x = np.array([s["dist"] for s in sweep]); y = np.array([s["gain"] for s in sweep])
rho = stats.spearmanr(x, y); pear = stats.pearsonr(x, y)
sl, ic = np.polyfit(x, y, 1)
print(f"\n   across the synthetic sweep ({len(sweep)} compositions):")
print(f"   Spearman rho = {rho[0]:+.3f} (p = {rho[1]:.4f});  "
      f"Pearson r = {pear[0]:+.3f} (p = {pear[1]:.4f});  slope = {sl:+.3f}")
print(f"   training cohort tumour fraction = {tr_frac:.2f}", flush=True)

json.dump({"auc_ours": auc_ours, "auc_ours_n1": auc_ours_n1,
           "null_mean": float(null.mean()), "null_p95": float(np.percentile(null, 95)),
           "null_max": float(null.max()), "p_vs_random": p_null,
           "n_null": int(len(null)), "benchmark": bench,
           "mechanism_cohorts": pts, "mechanism_sweep": sweep,
           "train_frac": tr_frac,
           "mech_spearman": [float(rho[0]), float(rho[1])],
           "mech_pearson": [float(pear[0]), float(pear[1])],
           "mech_slope": float(sl), "mech_intercept": float(ic)},
          open(f"{W}/strengthen.json", "w"), indent=2)
np.savez_compressed(f"{W}/null_dist.npz", null=null)
print("\nsaved work/strengthen.json", flush=True)
