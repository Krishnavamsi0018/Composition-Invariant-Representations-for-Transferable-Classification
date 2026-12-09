"""Step 43 - validate Proposition 1 on synthetic data, with no biology anywhere.

The proposition is domain-free: it says that under cohort-wise standardisation the
effective decision threshold of a score linear in the representation is an affine function
of the batch's class proportion, with slope Delta = sum_j w_j delta_j / sigma_j(B). The
manuscript tested that prediction on six transcriptome cohorts, which leaves the obvious
objection that the effect might be a peculiarity of expression arrays.

This script tests the closed form itself on data generated from a known model, where
delta and sigma are not estimated but set. Three things are measured.

  (a) Specificity and sensitivity against batch composition, for six classifier families,
      under cohort-wise standardisation (N1) and the within-sample rank transform (N2).
      The corollary predicts every family moves under N1 and none moves under N2.

  (b) The mean score of a FIXED evaluation set embedded in batches of varying composition,
      against the score the proposition predicts analytically. This is the direct test:
      the formula either reproduces the observed curve or it does not.

  (c) Observed against predicted slope across twelve configurations varying dimension,
      number of informative features, effect size and batch size. If the closed form is
      right these lie on the identity line.

Deterministic: every random draw is seeded.
"""
import json, os, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.makedirs("work", exist_ok=True)
SEED = 20261208


def make_truth(p, k, eff, seed):
    """Class-conditional means: class 0 at m, class 1 at m + delta."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 1, p)
    delta = np.zeros(p)
    idx = rng.choice(p, k, replace=False)
    signs = rng.choice([-1.0, 1.0], k)
    delta[idx] = signs * eff
    return m, delta


def draw(n, pi, m, delta, seed):
    rng = np.random.default_rng(seed)
    n1 = int(round(n * pi))
    y = np.concatenate([np.ones(n1), np.zeros(n - n1)]).astype(int)
    X = rng.normal(0, 1, (n, len(m))) + m + np.outer(y, delta)
    o = rng.permutation(n)
    return X[o], y[o]


def n1_rep(X):
    """Cohort-wise standardisation: parameters estimated from the batch itself."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def n2_rep(X, train_mu=None, train_sd=None):
    """Within-sample rank: each instance ranked among its own features."""
    R = np.argsort(np.argsort(X, axis=1), axis=1) / (X.shape[1] - 1)
    if train_mu is None:
        train_mu, train_sd = R.mean(0), R.std(0)
        train_sd[train_sd == 0] = 1.0
    return (R - train_mu) / train_sd, train_mu, train_sd


MODELS = lambda: {
    "Logistic regression": LogisticRegression(max_iter=4000),
    "Linear SVM": SVC(kernel="linear", probability=False),
    "RBF SVM": SVC(kernel="rbf", probability=False),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
    "k-nearest neighbours": KNeighborsClassifier(7),
    "Gaussian naive Bayes": GaussianNB(),
}

P, K, EFF = 200, 20, 0.8
N_TRAIN, PI_TRAIN, N_BATCH, N_EVAL = 400, 0.75, 240, 80
GRID = [round(x, 2) for x in np.arange(0.10, 0.91, 0.10)]

m, delta = make_truth(P, K, EFF, SEED)
Xtr, ytr = draw(N_TRAIN, PI_TRAIN, m, delta, SEED + 1)
Xev, yev = draw(N_EVAL, 0.50, m, delta, SEED + 2)          # the fixed specimens
Xfill, yfill = draw(4000, 0.50, m, delta, SEED + 3)        # filler pool

# ---- train under each representation
Ztr, _, _ = n1_rep(Xtr)
Rtr, rmu, rsd = n2_rep(Xtr)
fit1, fit2 = {}, {}
for name, mdl in MODELS().items():
    fit1[name] = mdl.fit(Ztr, ytr)
for name, mdl in MODELS().items():
    fit2[name] = mdl.fit(Rtr, ytr)
print(f"trained {len(fit1)} families on {N_TRAIN} instances, pi_train = {PI_TRAIN}")

# the linear score used for the analytic comparison
lin = fit1["Logistic regression"]
w, c = lin.coef_.ravel(), float(lin.intercept_[0])

rows = []
for pi in GRID:
    # build a batch containing the fixed evaluation set at the target composition
    need1 = int(round(N_BATCH * pi)) - int(yev.sum())
    need0 = (N_BATCH - int(round(N_BATCH * pi))) - int((yev == 0).sum())
    if need1 < 0 or need0 < 0:
        continue
    i1 = np.where(yfill == 1)[0][:need1]
    i0 = np.where(yfill == 0)[0][:need0]
    Xb = np.vstack([Xev, Xfill[i1], Xfill[i0]])
    yb = np.concatenate([yev, yfill[i1], yfill[i0]])
    pi_actual = float(yb.mean())

    Zb, mu_b, sd_b = n1_rep(Xb)
    Zev = Zb[:N_EVAL]
    Rev, _, _ = n2_rep(Xev, rmu, rsd)

    # observed vs predicted mean score on the FIXED set
    s_obs = float((Zev @ w).mean() + c)
    Delta = float(np.sum(w * delta / sd_b))
    s0 = float((((Xev - m) / sd_b) @ w).mean() + c)
    s_pred = s0 - pi_actual * Delta

    rec = dict(pi=pi_actual, Delta=Delta, s_obs=s_obs, s_pred=s_pred, s0=s0)
    for name in fit1:
        p1 = fit1[name].predict(Zev)
        p2 = fit2[name].predict(Rev)
        for tag, pr in (("n1", p1), ("n2", p2)):
            sp = float(((pr == 0) & (yev == 0)).sum() / max((yev == 0).sum(), 1))
            sn = float(((pr == 1) & (yev == 1)).sum() / max((yev == 1).sum(), 1))
            rec[f"{tag}_spec_{name}"] = sp
            rec[f"{tag}_sens_{name}"] = sn
    rows.append(rec)

pis = np.array([r["pi"] for r in rows])
obs = np.array([r["s_obs"] for r in rows])
pred = np.array([r["s_pred"] for r in rows])
mae = float(np.abs(obs - pred).mean())
rng_obs = float(obs.max() - obs.min())
slope_obs = float(np.polyfit(pis, obs, 1)[0])
slope_pred = -float(np.mean([r["Delta"] for r in rows]))
r_oc = float(np.corrcoef(obs, pred)[0, 1])
print(f"\nfixed-set mean score vs composition:")
print(f"  observed slope {slope_obs:+.3f} | predicted -Delta {slope_pred:+.3f} "
      f"| ratio {slope_obs / slope_pred:.3f}")
print(f"  mean abs error {mae:.4f} over a {rng_obs:.3f} range "
      f"({100 * mae / rng_obs:.1f}% of range), r = {r_oc:.4f}")

# ---- specificity swing per family
swing = {}
for name in fit1:
    a = np.array([r[f"n1_spec_{name}"] for r in rows])
    b = np.array([r[f"n2_spec_{name}"] for r in rows])
    swing[name] = dict(n1_min=float(a.min()), n1_max=float(a.max()),
                       n2_min=float(b.min()), n2_max=float(b.max()),
                       n1_range=float(a.max() - a.min()), n2_range=float(b.max() - b.min()))
print("\nspecificity across compositions (min-max):")
for k2, v in swing.items():
    print(f"  {k2:24s} N1 {v['n1_min']:.2f}-{v['n1_max']:.2f} (range {v['n1_range']:.2f})"
          f"   N2 {v['n2_min']:.2f}-{v['n2_max']:.2f} (range {v['n2_range']:.2f})")

# ---- (c) predicted vs observed slope across configurations
configs, s_obs_l, s_pred_l = [], [], []
cid = 0
for p_ in (100, 200, 400):
    for k_ in (10, 40):
        for eff_ in (0.5, 1.0):
            cid += 1
            mm, dd = make_truth(p_, k_, eff_, SEED + 100 + cid)
            Xa, ya = draw(N_TRAIN, PI_TRAIN, mm, dd, SEED + 200 + cid)
            Za, _, _ = n1_rep(Xa)
            L = LogisticRegression(max_iter=4000).fit(Za, ya)
            ww, cc = L.coef_.ravel(), float(L.intercept_[0])
            Xe, ye = draw(N_EVAL, 0.50, mm, dd, SEED + 300 + cid)
            Xf, yf = draw(3000, 0.50, mm, dd, SEED + 400 + cid)
            oo, dl = [], []
            for pi in GRID:
                n1n = int(round(N_BATCH * pi)) - int(ye.sum())
                n0n = (N_BATCH - int(round(N_BATCH * pi))) - int((ye == 0).sum())
                if n1n < 0 or n0n < 0:
                    continue
                Xb = np.vstack([Xe, Xf[yf == 1][:n1n], Xf[yf == 0][:n0n]])
                Zb, _, sdb = n1_rep(Xb)
                oo.append(((Zb[:N_EVAL] @ ww).mean() + cc,
                           float(np.vstack([Xe, Xf[yf == 1][:n1n], Xf[yf == 0][:n0n]]).shape[0])))
                dl.append(np.sum(ww * dd / sdb))
                oo[-1] = oo[-1][0]
            gp = np.array(GRID[:len(oo)])
            s_obs_l.append(float(np.polyfit(gp, np.array(oo), 1)[0]))
            s_pred_l.append(-float(np.mean(dl)))
            configs.append(dict(p=p_, k=k_, eff=eff_,
                                slope_obs=s_obs_l[-1], slope_pred=s_pred_l[-1]))
so, sp_ = np.array(s_obs_l), np.array(s_pred_l)
fit_slope = float(np.polyfit(sp_, so, 1)[0])
r_cfg = float(np.corrcoef(sp_, so)[0, 1])
print(f"\n{len(configs)} configurations: observed vs predicted slope "
      f"r = {r_cfg:.4f}, regression slope {fit_slope:.3f}")

json.dump(dict(setup=dict(p=P, k=K, eff=EFF, n_train=N_TRAIN, pi_train=PI_TRAIN,
                          n_batch=N_BATCH, n_eval=N_EVAL, seed=SEED),
               grid=rows, swing=swing, configs=configs,
               summary=dict(slope_obs=slope_obs, slope_pred=slope_pred,
                            ratio=slope_obs / slope_pred, mae=mae,
                            mae_pct_range=100 * mae / rng_obs, r_curve=r_oc,
                            r_configs=r_cfg, regression_slope=fit_slope)),
          open("work/synth.json", "w"), indent=2)
print("\nsaved work/synth.json")
