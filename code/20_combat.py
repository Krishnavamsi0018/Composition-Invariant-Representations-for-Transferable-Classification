"""Paper 1, step 20 - does the standard batch-correction remedy solve the problem?

ComBat is the method a reviewer will ask about first, and the manuscript currently defers
it to future work. Two experiments settle it with the data already in hand.

  A  Retrospective use, which is the favourable case. ComBat is given the discovery and
     one external cohort together, with batch labels, and the model is refitted on the
     corrected training data and applied to the corrected external data.

  B  The deployment question. ComBat estimates its correction from the batch it is given,
     so the correction a patient receives depends on who else is in that batch. Holding
     the specimens fixed and varying only the composition of the batch submitted to
     ComBat shows whether its operating point moves.

Experiment B is the one that matters: a correction that cannot be computed for a single
patient is not deployable, however well it performs retrospectively.
"""
import json, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from combat.pycombat import pycombat

W, SEED = "work", 42
EXT = ["GSE54129", "GSE13911", "GSE79973"]
raw = np.load(f"{W}/detect_raw.npz", allow_pickle=True)
dz = np.load(f"{W}/detect_matrices.npz", allow_pickle=True)
rb = json.load(open(f"{W}/robust_results.json"))
panel = json.load(open(f"{W}/panel.json"))["panel"]
genes = [str(g) for g in dz["genes"]]
gi = {g: i for i, g in enumerate(genes)}
pidx = np.array([gi[g] for g in panel])
ytr = dz["ytr"].astype(int)
Xtr = raw["Xtr"].astype(np.float64)
Xe = {g: raw[f"X_{g}"].astype(np.float64) for g in EXT}
ye = {g: dz[f"y_{g}"].astype(int) for g in EXT}
bp1 = rb["results"]["N1_cohort_zscore"]["Gradient Boosting"]["best_params"]
bp2 = rb["results"]["N2_sample_rank"]["Gradient Boosting"]["best_params"]
print(f"panel {len(panel)} genes | discovery {Xtr.shape}", flush=True)


def mk(p):
    return GradientBoostingClassifier(random_state=SEED, n_estimators=int(p["n_estimators"]),
                                      learning_rate=float(p["learning_rate"]),
                                      max_depth=int(p["max_depth"]))


def spec_sens(y, yh):
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return tn / max(tn + fp, 1), tp / max(tp + fn, 1)


def run_combat(blocks):
    """blocks: list of (name, array samples x genes). Returns list of corrected arrays."""
    X = np.vstack(blocks_arrays := [b[1] for b in blocks])
    batch = np.concatenate([[i] * b[1].shape[0] for i, b in enumerate(blocks)])
    # pycombat expects genes x samples
    df = pd.DataFrame(X.T)
    keep = df.var(axis=1).values > 1e-8
    out = np.array(df.values, dtype=float)
    corr = pycombat(pd.DataFrame(df.values[keep]), list(batch)).values
    out[keep] = corr
    res, s = [], 0
    for i, b in enumerate(blocks):
        n = b[1].shape[0]
        res.append(out.T[s:s + n])
        s += n
    return res


# ------------------------------------------------------------------ A
print("\n" + "=" * 76)
print("A  ComBat used retrospectively (given both cohorts and their batch labels)")
print("=" * 76)
A = {}
for g in EXT:
    ctr, cex = run_combat([("train", Xtr[:, pidx]), (g, Xe[g][:, pidx])])
    m = mk(bp1).fit(ctr, ytr)
    p = m.predict_proba(cex)[:, 1]
    sp, sn = spec_sens(ye[g], (p >= 0.5).astype(int))
    auc = roc_auc_score(ye[g], p)
    # comparators from the manuscript
    n1 = rb["results"]["N1_cohort_zscore"]["Gradient Boosting"][g]
    n2 = rb["results"]["N2_sample_rank"]["Gradient Boosting"][g]
    A[g] = dict(auc=float(auc), sp=float(sp), sn=float(sn),
                n1_auc=n1["auroc"], n1_sp=n1["specificity"],
                n2_auc=n2["auroc"], n2_sp=n2["specificity"])
    print(f"  {g:10s} ComBat AUROC {auc:.3f} Sp {sp:.2f} Sn {sn:.2f}   |   "
          f"N1 {n1['auroc']:.3f}/{n1['specificity']:.2f}   N2 {n2['auroc']:.3f}/"
          f"{n2['specificity']:.2f}", flush=True)

# pooled
ctr_all, *cex_all = run_combat([("train", Xtr[:, pidx])] + [(g, Xe[g][:, pidx]) for g in EXT])
m = mk(bp1).fit(ctr_all, ytr)
pp = np.concatenate([m.predict_proba(c)[:, 1] for c in cex_all])
yy = np.concatenate([ye[g] for g in EXT])
sp, sn = spec_sens(yy, (pp >= 0.5).astype(int))
pooled = dict(auc=float(roc_auc_score(yy, pp)), sp=float(sp), sn=float(sn))
print(f"  {'POOLED':10s} ComBat AUROC {pooled['auc']:.3f} Sp {pooled['sp']:.2f} "
      f"Sn {pooled['sn']:.2f}   |   N1 0.911/0.47   N2 0.958/0.84", flush=True)

# ------------------------------------------------------------------ B
print("\n" + "=" * 76)
print("B  Does ComBat's operating point depend on the composition of the batch it is given?")
print("   Specimens are held fixed; only the composition of the submitted batch varies.")
print("=" * 76)
Xs = np.vstack([Xe[g][:, pidx] for g in ["GSE13911", "GSE79973"]])
ys = np.concatenate([ye[g] for g in ["GSE13911", "GSE79973"]])
T, N = np.where(ys == 1)[0], np.where(ys == 0)[0]
rng = np.random.default_rng(SEED)
rows = []
for f in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    sps, sns_ = [], []
    for rep in range(12):
        nt = int(round(40 * f)); nn = 40 - nt
        if nt > len(T) or nn > len(N) or nt < 2 or nn < 2:
            continue
        idx = np.concatenate([rng.choice(T, nt, False), rng.choice(N, nn, False)])
        ctr, cex = run_combat([("train", Xtr[:, pidx]), ("batch", Xs[idx])])
        mm = mk(bp1).fit(ctr, ytr)
        p = mm.predict_proba(cex)[:, 1]
        s1, s2 = spec_sens(ys[idx], (p >= 0.5).astype(int))
        sps.append(s1); sns_.append(s2)
    if not sps:
        continue
    n2sp = rb["case_mix"]["N2_sample_rank"][str(f)]["sp"][0]
    n1sp = rb["case_mix"]["N1_cohort_zscore"][str(f)]["sp"][0]
    rows.append(dict(frac=f, combat_sp=float(np.mean(sps)), combat_sp_sd=float(np.std(sps)),
                     combat_sn=float(np.mean(sns_)), n1_sp=n1sp, n2_sp=n2sp))
    print(f"   tumour {f:.1f}  ComBat Sp {np.mean(sps):.2f} +- {np.std(sps):.2f}   "
          f"N1 Sp {n1sp:.2f}   N2 Sp {n2sp:.2f}", flush=True)

x = np.array([r["frac"] for r in rows])
cb = np.array([r["combat_sp"] for r in rows])
n2 = np.array([r["n2_sp"] for r in rows])
n1 = np.array([r["n1_sp"] for r in rows])
print("\n   dependence of specificity on batch composition (Pearson r with tumour fraction):")
for nm, v in [("ComBat", cb), ("N1 cohort z-score", n1), ("N2 within-sample rank", n2)]:
    r = stats.pearsonr(x, v)
    print(f"      {nm:24s} r = {r[0]:+.3f}  p = {r[1]:.4f}   range {v.min():.2f}-{v.max():.2f}")
res = {nm: dict(r=float(stats.pearsonr(x, v)[0]), p=float(stats.pearsonr(x, v)[1]),
                lo=float(v.min()), hi=float(v.max()), span=float(v.max() - v.min()))
       for nm, v in [("ComBat", cb), ("N1", n1), ("N2", n2)]}

json.dump({"retrospective": A, "retrospective_pooled": pooled,
           "composition_sweep": rows, "dependence": res},
          open(f"{W}/combat.json", "w"), indent=2)
print("\nsaved work/combat.json", flush=True)
