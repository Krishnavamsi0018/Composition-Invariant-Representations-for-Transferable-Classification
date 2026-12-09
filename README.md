# Composition-invariant representations and exact attribution under batch shift

Code and run instructions for two companion studies on how a preprocessing step
estimated from the batch under test destroys the external validity of a classifier
built on top of it, and what that does to the explanations of that classifier.

| | Study | Modality | Representation under test |
|---|---|---|---|
| **A** | *Composition-Invariant Representations for Transferable Classification: Why Internally Validated Models Fail Across Batches* | Gene expression (6 cohorts, n = 1,246) | within-sample **rank** transform |
| **B** | *Stable Explanations Do Not Imply Transferable Models: Exact Attribution under Batch Shift* | DNA methylation (4 cohorts, n = 550) | within-sample **contrast** score |

Both studies use public NCBI GEO cohorts as a benchmark, chosen because their batch
structure is large, documented and reproducible. No clinical claim is made from the
results.

---

## 1. Environment

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

Python 3.11.9. Versions in `requirements.txt` are the ones the reported numbers were
produced under, not floors. Two notes:

- **`pandas` is pinned to 2.2.3.** This is a constraint of the machine the work was done
  on (an Application Control policy blocked other builds), not a correctness requirement.
- **`combat`** supplies `combat.pycombat`, used only by `code/20_combat.py`.
- Survival analysis uses `statsmodels.duration`; `lifelines` is **not** a dependency.

## 2. Data

Nothing in `data/`, `data3/` or `data4/` is committed — the raw matrices run to several
gigabytes. Download them from GEO and place them under the exact filenames below. All
scripts are run **from the repository root**, and the directory names are literals in the
code, so the layout matters.

### Study A — gene expression → `data/`

| File | Source |
|---|---|
| `GSE66229.txt.gz` | GEO series matrix (discovery, GPL570) |
| `GSE54129.txt.gz` | GEO series matrix (external, GPL570) |
| `GSE13911.txt.gz` | GEO series matrix (external, GPL570) |
| `GSE79973.txt.gz` | GEO series matrix (external, GPL570) |
| `GSE15459.txt.gz` | GEO series matrix (secondary task, GPL570) |
| `GSE84437.txt.gz` | GEO series matrix (secondary task, GPL6947) |
| `GPL570_platform.txt` | GEO platform table, full table view |
| `GPL6947_platform.txt` | GEO platform table, full table view |

Series matrices come from
`https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/<ACCESSION>/matrix/`.
Platform tables come from the `targ=self&form=text&view=data` export on each GPL page;
`01_prepare.py` expects a tab-separated table whose header row begins with `ID`, with a
`Gene Symbol` column for GPL570 and a `Symbol` column for GPL6947.

### Study B — DNA methylation → `data3/` and `data4/`

| File | Directory | Source |
|---|---|---|
| `GSE103186.txt.gz` | `data3/` | GEO series matrix (discovery, 450K) |
| `GSE127857.txt.gz` | `data3/` | GEO series matrix (cascade, 450K) |
| `GSE99553.txt.gz` | `data4/` | GEO series matrix (risk, 450K) |
| `GSE199898_proc.txt.gz` | `data4/` | GEO supplementary processed matrix (FFPE, EPIC v2) |
| `probe_annot.json.gz` | `data3/` | **generated** — see below |

The CpG annotation is not downloaded by hand. `code/p3_annot.py` streams the GPL13534
platform table from GEO and writes `data3/probe_annot.json.gz`, keeping only probe →
gene, chromosome, island relation and gene region. Run it once, first:

```bash
mkdir -p data3 data4 work work4 figs figs4
python code/p3_annot.py
```

> **On cohort count.** `code/p4_01_prepare.py` declares a fifth, organoid cohort
> (`GSE210995`, EPIC). It was **not** included in the reported analysis. The script skips
> any cohort whose file is absent and the downstream scripts derive their cohort list from
> what was actually assembled, so the four-cohort results reproduce without it. Supplying
> `data4/GSE210995.txt.gz` would add it and change the reported numbers.

## 3. Run order

Both pipelines are deterministic under fixed seeds. Run from the repository root.

### Study A — gene expression

```bash
python code/01_prepare.py          # parse series matrices, map probes to symbols   -> work/
python code/02_features.py         # feature selection, build the 8-feature panel
python code/03_detect_models.py    # 11 classifier families, internal CV + external
python code/05_robust.py           # N1 / N2 representations, composition experiment
python code/06_xai.py              # TreeSHAP attributions
python code/09_diagnose.py         # bootstrap CIs, McNemar, calibration
python code/14_strengthen.py       # 500 random panels, published panels, mechanism
python code/20_combat.py           # ComBat arm of the composition experiment
python code/04_prognosis.py        # secondary task (survival)
python code/04b_prog_oof.py        # out-of-fold scores for the secondary task
python code/43_synthetic.py        # synthetic validation of the closed form        -> work/synth.json
python code/07_figures.py          # main figures                                   -> figs/
python code/15_fig12.py            # figure 12
python code/21_fig13.py            # figure 13
python code/44_fig14.py            # figure 14, synthetic validation
```

`43_synthetic.py` needs no downloaded data: it generates instances from a known
two-Gaussian model and checks the predicted threshold displacement against the observed
one. It is the quickest way to see the central claim reproduce, and it runs in under a
minute.

### Study B — DNA methylation

```bash
python code/p3_annot.py            # CpG annotation                           -> data3/
python code/p4_01_prepare.py       # assemble cohorts on a common CpG space   -> work4/meth5.npz
python code/p4_01b_add_ffpe.py     # attach the FFPE cohort
python code/p4_verify_map.py       # verify FFPE sample mapping by predicted sex
python code/p4_02_model.py         # both representations, internal + external
python code/p4_03_xai.py           # exact attribution and rank stability
python code/p4_06_benchmark.py     # external benchmarks, offset-vs-gain analysis
python code/p4_04_figures.py       # all figures                               -> figs4/
```

`p4_verify_map.py` is a check, not a transform: `GSE199898` deposits its matrix with
unlabelled sample columns, and rather than assume the obvious ordering the mapping is
verified independently from methylation-predicted sex. It writes
`work4/gse199898_mapcheck.json`. Run it before trusting any FFPE result.

## 4. Expected outputs

| Path | Contents |
|---|---|
| `work/` | per-cohort `.npz` matrices, `cohort_summary.json`, model and robustness results |
| `work/synth.json` | synthetic validation: per-composition scores, per-family swings, 12 configurations |
| `work4/cohorts.json` | cohort manifest — 337,676 common autosomal CpGs across 4 cohorts |
| `work4/meth5.npz` | assembled β matrices (large, ~660 MB) |
| `work4/results.json`, `scores.npz` | model performance and per-sample scores |
| `work4/xai.json`, `xai.npz` | attributions and cross-cohort rank agreement |
| `work4/benchmark.json` | external benchmarks and the offset-vs-gain correlation |
| `figs/`, `figs4/` | manuscript figures as PNG |

`p4_01_prepare.py` prints the common-probe count and per-cohort class counts as it runs;
those lines are the quickest check that the assembly matched what is reported
(337,676 probes; GSE103186 n=191, GSE127857 n=111, GSE99553 n=84, GSE199898 n=164).

## 5. Scope

These scripts are the analysis pipelines only. Figure and manuscript assembly scripts are
deliberately excluded — they contain no analysis and would not help a reader check a
result.

## 6. Licence and citation

Code is released under the MIT Licence (see `LICENSE`). The GEO datasets remain under the
terms set by their depositors. If you use this code, please cite the relevant study; full
references will be added here on publication.
