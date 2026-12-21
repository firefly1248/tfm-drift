# tfm-drift

Do tabular foundation models keep their lead over tuned gradient boosters when the test data drifts? The pre-registered design is in [plan.md](plan.md).

Datasets, the loader and the model wrappers come from [SmallDataBenchmarks](https://github.com/firefly1248/SmallDataBenchmarks), read in place: clone it next to this folder or set `SDB_ROOT`.

Setup:

1. Clone SDB next to this folder, or set `SDB_ROOT`. Any SDB commit works whose `benchmark/` and `config.py` match b25cf15; `sdb.assert_pinned` checks this (checked at b7ec006). `plan.md` names this commit as d8c2e7b, its hash before SDB's author emails were rewritten on 2026-11-21; the tree is the same.
2. `uv sync`
3. Study A only: build SDB's prepared files with SDB's `scripts/es_time_prep.py`, following SDB's `results/es_time/DATA_SOURCES.md`. himalaya and f1-dnf need their own access terms. Without this step Study B, the tests and the analysis from the release archive (step 5) still run, and the gate prints that Study A is skipped.
4. Gate and tests: `uv run python -m scripts.drift_windows`, then `uv run pytest`.
5. Get the run checkpoints, either from the release or by running the queue (609 runs, about 21 machine hours).
   - Release: download `drift_runs.tar.xz` from [checkpoints-2026-11-21](https://github.com/firefly1248/tfm-drift/releases/tag/checkpoints-2026-11-21) and extract it at the repository root with `tar -xJf drift_runs.tar.xz`. It holds the 567 checkpoints that are analyzed (himalaya and f1-dnf are not in it); `results/runs_manifest.json` lists the sha256 of every file. The TabPFN and TabFM predictions in it fall under their weights' non-commercial licenses (see Licenses).
   - Queue: `mkdir -p logs`, then `uv run python -m scripts.drift_queue > logs/queue.log 2>&1`. Add `--skip-study-a` if step 3 was skipped.
6. Analysis (about 1.5 minutes) and figures: `uv run python -m scripts.drift_analysis --checks-reviewed` writes `results/drift_*.csv`, and `uv run python -m scripts.drift_figures` writes `results/figures/*.png`. Without `--checks-reviewed` the analysis stops after the checks.

The gate's counts reproduce exactly across platforms, while `mean_z` and `mean_z2` can differ by about 1e-5 (PCA numerics).

## Findings

### In short

- Under injected drift (Study B, ten datasets) none of the five pre-registered tests is rejected.
- On covariate and prior drift (H1 to H4) the 95 % intervals lie within about 0.009 of zero. That does not rule out a change of about half a typical lead (the median control lead in ROC AUC at T4 is 0.014), so it is no equivalence result.
- Under covariate drift, the refit gain showed no detectable difference between the families (H2: estimate 0.0000, interval -0.0033 to 0.0067).
- Under concept drift the point estimate favors the foundation models (H5: share difference 0.040), but the interval includes zero (-0.013 to 0.085, Holm p 0.62).
- On real time-ordered data (Study A, seven datasets, descriptive, no p-values) the foundation-model lead in ROC AUC at T4 is positive on 5 of 7 datasets for a static model and on 7 of 7 with a sliding refit. A sliding refit raised ROC AUC at T4 on 6 of 7 datasets for both families.

Every window is small (200 to 2,000 rows), the regime where foundation models are strongest, and the drift in Study B is synthetic.

Study B, the five primary tests (exact Wilcoxon on per-dataset values, Hodges-Lehmann estimate with its 95 % interval, Holm over five). No test is rejected.

| test | n | estimate | 95 % interval | p | Holm p | positive means |
|---|---|---|---|---|---|---|
| H1 lead in ROC AUC at T4, covariate minus control | 10 | -0.0016 | -0.0089 to 0.0017 | 0.32 | 1.00 | the TFM lead grows |
| H2 lead in refit gain (S1 - S0), ROC AUC, covariate minus control | 10 | 0.0000 | -0.0033 to 0.0067 | 1.00 | 1.00 | a refit helps TFMs more |
| H3 lead in S1 - S0*, log loss, prior minus control | 10 | 0.0031 | -0.0022 to 0.0084 | 0.28 | 1.00 | the refit beyond an intercept helps TFMs less |
| H4 lead in log loss at T4, covariate minus control | 10 | 0.0024 | -0.0033 to 0.0083 | 0.56 | 1.00 | TFMs lose ground |
| H5 TFM share minus booster share, region, ROC AUC | 11 | 0.040 | -0.013 to 0.085 | 0.12 | 0.62 | TFMs recover a larger share |

![Five primary tests](results/figures/primary_tests.png)

Gray dots: one dataset each, ordered by value (each panel has its own x scale). Blue diamond and bar: Hodges-Lehmann estimate and 95 % interval.

- The intervals of H1 to H4 lie within about 0.009 of zero, but single datasets move more: up to 0.02 (hill-valley-with-noise in H1, H2 and H4; qsar-biodegradation 0.015 in H3). The control lead in ROC AUC at T4 is 0.004 to 0.048 on nine datasets (median 0.014; 0.43 on hill-valley-with-noise), so an interval this wide does not exclude a change of about half a typical lead. This is no equivalence result.
- H2 and H3 are contrasts of the refit gain, not leads.
- The tilted block is easier than the control's for the boosters in ROC AUC (CatBoost, LightGBM and XGBoost higher on 9, 9 and 8 of 10 datasets) but not clearly for the TFMs (TabFM, TabPFN-3.5 and TabICLv2 on 5, 6 and 7 of 10). Log loss is lower on 5 of 10 for CatBoost and for each TFM.
- H5 ran on 11 of 12 datasets (hill-valley-with-noise fails the guard, as expected; the oracle gains on the 11 run from 0.24 to 0.64). It is not rejected, so the reading rule of plan 5 is not applied.

Reported next to the tests, with no verdict:

| quantity | n | estimate | 95 % interval | p |
|---|---|---|---|---|
| H3, prior 0.5 alone | 10 | 0.0020 | -0.0056 to 0.0101 | 0.43 |
| H3, prior 2 alone | 10 | 0.0042 | -0.0029 to 0.0112 | 0.38 |
| lead in S1, covariate minus control (equals H1 + H2) | 10 | -0.0029 | -0.0055 to 0.0016 | 0.13 |
| lead in S1, region minus control | 9 | 0.0044 | -0.0918 to 0.0233 | 0.73 |
| log error ratio, covariate minus control | 10 | 0.034 | -0.037 to 0.117 | 0.32 |
| H5 rule 1: lead in S1 - S0 at T4, region | 11 | 0.029 | 0.005 to 0.055 | 0.019 |
| H5 rule 2: share difference outside the band | 11 | 0.027 | 0.003 to 0.054 | 0.014 |

Leaving out bank-marketing-full takes H5 to p = 0.02 (unadjusted, 10 datasets). The control diagnostic (check 6) does not exclude zero for either outcome. The noise and swap arms pass the oracle-gain guard on two datasets each, so their shares are descriptive. Every exploratory table is a `results/drift_*.csv`: per-model scores, the leads by strategy and block (S2 included), the dose slopes, the static model next to the control, calibration slopes, the comparison with the benchmark's random-split lead, and the Study A curves with signs.

Study A (descriptive, no p-values; the intervals resample rows independently and ignore serial dependence, so they are too narrow on autocorrelated streams such as elec): at T4 under S0 the TFM lead in ROC AUC is positive on 5 of 7 datasets, under S1 on 7 of 7. A sliding refit raises ROC AUC at T4 on 6 of 7 datasets for TFMs and for boosters; the 95 % interval of the gain excludes zero on 5 and 6.

Exploratory: `results/drift_study_a_curves_block.csv` holds the Study A curves with a circular moving-block bootstrap of the time-ordered rows (L = 13, the rounded cube root of the block size, and L = 100; the `L` column). The widest ratio of the lead's band in ROC AUC at T4, block over independent rows, over S0, S1 and S2, for L = 13 and L = 100: bank-full 1.15 and 1.38, elec 1.77 and 2.35, hotels 1.08 and 1.30, nba 1.01 and 0.92, nebraska-weather 1.36 and 1.74, nycflights 1.09 and 1.04, wildlife 1.14 and 1.20.

![Study A, ROC AUC over T1 to T4](results/figures/study_a_curves.png)

Family means under S0 (band: 95 % bootstrap of rows), S1 and S2 for each Study A dataset; each panel has its own y scale.

More figures:

- [lead_by_block.png](results/figures/lead_by_block.png): the change of the S0 lead in ROC AUC since T1 under every Study B arm, one line per dataset.
- [h5_shares.png](results/figures/h5_shares.png): the share of its own oracle gain that each family recovers in the region arm.
- [study_a_lead.png](results/figures/study_a_lead.png): the Study A lead (TFMs minus boosters) by strategy, with a paired bootstrap band.

Checks. 609 runs were made (588 from the queue in 21.2 h, 21 from the pilot); the 567 that are analyzed (see Study A scope below) are all present, with no missing cell or score and no non-finite score. Every dataset's label 1 is the minority class of the dataset (single blocks of hill-valley-with-noise exceed 0.5 by sampling); the control prevalence is at most 0.496 and no model's S0 ROC AUC at T1 is below 0.5. Two checks are flagged and read, and none is a fault of the code:

- 82 cells hold a single distinct prediction: logistic regression on bank-full (21 cells in the 3 runs, where the selected penalty, C at most 0.01 with l1_ratio 0.5 or 1.0, zeroes every coefficient) and XGBoost on hill-valley-with-noise (61 cells, seeds 0 and 5, ROC AUC exactly 0.5).
- 19 of 3,290 seed-mean cells and 418 of 15,750 single-seed cells sit within 0.01 of their AP floor, all where the models have no signal: the boosters on hill-valley-with-noise (359 single-seed cells), bank-full of Study A (49; every model's S0 seed-mean ROC AUC is 0.49 to 0.58, while S1 and S2 reach 0.71 at T4), and logistic regression on banana (10).

First-public dates of the Study A datasets (plan 4.1; sources and confidence in `results/study_a_first_public.csv`). All seven were public years before any TFM used here, so Study A cannot separate pretraining exposure from robustness to drift.

| dataset | first public |
|---|---|
| hotels | 2018-11 |
| wildlife | 2009-04-24 for all fields (records from 1990, part public earlier) |
| nba | 2015-05-21 |
| elec | 1999 (technical report; not seen at the source) |
| nebraska-weather | by 2011-10 |
| nycflights | 2014-07-22 |
| bank-full | 2012-02-13 |

## v2

[plan_v2.md](plan_v2.md) adds a second study on more datasets: B2 (30 datasets, training windows of about 200 to 2,000 rows, 5 or 10 seeds) with a covariate tilt toward high z^2 (family E), an extrapolation arm (family X, 23 datasets) and a center tilt toward low z^2 (family T, 29 datasets), and Study C (9 datasets, windows of 1,000, 5,000 and 20,000 rows). Amendment 2 at the end of plan section 14 adds family T and the sign-aware reading; Amendment 3 adds a reference fit for the center tilt, written before any of its runs; Amendment 4 adds a concept arm K, a label flip on the stored control blocks (family K, 18 datasets), as a fifth Holm family, written after a dose pilot on three datasets and before the family was computed.

Every number below is in `results/v2/*.csv`. Pipeline: `scripts/drift_queue_v2.py` (runs), `drift_gate_tiltc.py`, `drift_analysis_v2.py`, `drift_companions_v2.py`, `drift_family_t_v2.py`, `drift_tiltc_reference_v2.py`, `drift_concept_v2.py`, `drift_concept_family_v2.py`, `drift_margin_sensitivity_v2.py`, `drift_power_v2.py`, `drift_real_cost_v2.py`, `drift_figures_v2.py`. The v2 checkpoints are not released; the tests can be re-derived from the `scores_*.csv` tables.

### In short

- Family E (tilt toward high z^2): equivalence within the margins, but the drift was too weak to test robustness. The tilt made the task easier: family ROC AUC rose by 0.0032 for the TFMs and by 0.0041 for the boosters, both below the margin 0.005.
- Family T (center tilt, 29 datasets): the typical change of the ROC AUC lead is within 0.005 (E1t +0.0016, equivalent), but the drift was too weak to test robustness: the families' point estimates of the fall (-0.0062, -0.0077) pass the margin and the intervals do not. The reference fit reads equivalent, no shift harm shown, the fall is the harder rows: a refit on center rows recovers +0.0012 ROC AUC for the TFMs (interval -0.0004 to 0.0028) and +0.0002 for the boosters (-0.0021 to 0.0028). Every model falls, logistic regression most (see Readings). Log loss does not move (E3t reads the same).
- Family K (label flip above a moving threshold of the top feature, 18 datasets, stale S0 model): the drift is strong (ROC AUC falls by 0.0478 for the TFMs and 0.0428 for the boosters) and the lead does not stay within the margin: K1 -0.0030 (95 % interval -0.0074 to 0.0000, Holm 0.495), K2 +0.0323 in log loss, the TFMs worse (interval 0.0108 to 0.0543, Holm 0.978). No equivalence is shown for either.
- Family X (extrapolation, 23 datasets): X1 is not rejected (+0.0013, interval -0.0026 to +0.0086) and the interval is too wide to show equivalence at 0.005. X2 is -0.0079, in the TFMs' favor (p 0.042, Holm 0.083, not rejected). X is the arm that degrades both families.
- Study C: the TFM lead in ROC AUC at 20,000 rows is positive (C0 +0.0105, Holm 0.008), for TabPFN-3.5 and TabICLv2; the lead is smaller than at 1,000 rows on 8 of 9 datasets (C3 -0.0033, not rejected).

### Tests

| test | n | margin | estimate | interval | level | Holm p | reading |
|---|---|---|---|---|---|---|---|
| E1 ROC AUC lead at T4, tilt minus control | 30 | 0.005 | -0.0002 | -0.0017 to 0.0013 | 95 % | < 0.0001 | equivalent, drift too weak to test robustness |
| E2 refit gain lead, ROC AUC | 30 | 0.005 | -0.0010 | -0.0022 to 0.0003 | 90 % | < 0.0001 | equivalent, drift too weak to test robustness |
| E3 log loss lead at T4 | 30 | 0.009 | -0.00003 | -0.0030 to 0.0015 | 96.7 % | < 0.0001 | equivalent, drift too weak to test robustness |
| E1t ROC AUC lead at T4, center tilt minus control | 29 | 0.005 | 0.0016 | 0.0001 to 0.0031 | 90 % | 0.0008 | equivalent, drift too weak to test robustness |
| E3t log loss lead at T4, center tilt minus control | 29 | 0.009 | 0.0001 | -0.0013 to 0.0013 | 95 % | < 0.0001 | equivalent, drift too weak to test robustness |
| K1 ROC AUC lead at T4, label flip minus control | 18 | 0.005 | -0.0030 | -0.0074 to 0.0000 | 95 % | 0.495 | no equivalence shown at this margin |
| K2 log loss lead at T4, label flip minus control | 18 | 0.009 | 0.0323 | 0.0108 to 0.0543 | 90 % | 0.978 | no equivalence shown at this margin |

| test | n | estimate | 95 % interval | p | Holm p | reading |
|---|---|---|---|---|---|---|
| X1 ROC AUC lead, fit on B1x minus fit on U | 23 | 0.0013 | -0.0026 to 0.0086 | 0.445 | 0.445 | not rejected |
| X2 log loss lead | 23 | -0.0079 | -0.0203 to -0.0004 | 0.042 | 0.083 | not rejected |
| C0 control lead in ROC AUC at 20,000 rows | 9 | 0.0105 | 0.0040 to 0.0171 | 0.0039 | 0.0078 | lead above zero |
| C3 lead at 20,000 minus 1,000 rows | 9 | -0.0033 | -0.0065 to 0.0047 | 0.129 | 0.129 | not rejected |

E1 to E3, E1t, E3t, K1 and K2 are equivalence tests (two one-sided signed-rank tests); each interval is taken at the level its Holm step uses. X1, X2 and C3 are two-sided signed-rank tests; C0 is one-sided (is the lead above zero), and its p is the one-sided value. A positive ROC AUC lead favors the TFMs; a positive log loss lead means the TFMs are worse, so X2 = -0.0079 favors them. Study C's TFM family is TabPFN-3.5 and TabICLv2, because TabFM sees at most 5,000 rows of context. With TabFM added, C0 is +0.0065 (-0.0002 to 0.0150, one-sided p 0.037, 7 of 9 datasets positive; `x_companions.csv`).

![Estimates and intervals of the tests](results/v2/figures/fig1_estimates.png)

The log loss panel is flipped (right favors the TFMs), so X2 is drawn at +0.0079. The intervals have the levels above, and the margin band is drawn for every row that has a margin.

More figures: [fig2_window_size.png](results/v2/figures/fig2_window_size.png), [fig3_extrapolation.png](results/v2/figures/fig3_extrapolation.png), [fig4_family_changes.png](results/v2/figures/fig4_family_changes.png), [fig5_e1_per_dataset.png](results/v2/figures/fig5_e1_per_dataset.png).

### Readings

- E1 to E3 cannot be read as robustness to covariate drift: the whole interval of a family's own change must lie beyond the margin, and the tilt moved ROC AUC by +0.0032 (TFMs) and +0.0041 (boosters), making the task easier on 20 and 19 of 30 datasets (`e_companions.csv`). E2 is weak evidence: the refit gain under the tilt is -0.0008 for the TFMs and +0.0006 for the boosters, against a margin of 0.005.
- The between-dataset standard deviation of E1 is 0.0046 against 0.0043 for the root mean square seed standard error, so most of the spread between datasets is seed noise; 1 of the 9 datasets outside the margin is more than 2 standard errors from zero (`seed_noise.csv`).
- E1t. Under the center tilt the family ROC AUC falls by 0.0062 (TFMs, interval -0.0110 to -0.0012) and 0.0077 (boosters, -0.0142 to -0.0017). The reading requires the whole interval of a family's change to lie beyond the margin; this rule replaces the earlier one that compared the point estimate with the margin, and it was set after the family T results had been seen. The intervals reach inside the margin, 12 (TFMs) and 16 (boosters) of 29 datasets fall by more than 0.005 on their own, and the fall is not monotone over T1 to T4 (TFMs -0.0014, -0.0027, -0.0016, -0.0062).
- Margin sensitivity (`margin_sensitivity.csv`, exploratory, no verdict; the readings keep the pre-set margins). The unadjusted TOST p-value of E1t is 0.0061 at a margin of 0.004 and 0.066 at 0.003, so equivalence holds down to about 0.004. E1 holds down to 0.0015, E2 to 0.003, E3 (log loss) to 0.0027, E3t to 0.0018. X1 and X2 show no equivalence at any margin tried. Holm across a family would raise these p-values.
- The fall is not specific to a family. All seven models lose ROC AUC, from -0.0058 (TabFM) to -0.0098 (logistic regression), while log loss moves by at most 0.0018 for any model. E1t shows that the lead is the same on these central rows; the reference fit below tells whether the fall is harm from the shift or harder rows (`t_companions.csv`).
- Reference fit (Amendment 3, `tc_reference.csv`, exploratory, no verdict). At T4, fall_S0 is the change of the metric under the center tilt for the stored B1 fit, fall_S1 the same for a fit on center rows, and recovery is fall_S1 minus fall_S0 (the harm from the shift that a refit removes). ROC AUC, TFMs: -0.0062, -0.0052, +0.0012 (interval -0.0004 to 0.0028); boosters: -0.0077, -0.0073, +0.0002 (-0.0021 to 0.0028). Log loss, where positive means worse, TFMs: +0.0012, +0.0010, +0.0002 (-0.0018 to 0.0024); boosters: +0.0009, +0.0008, -0.0003 (-0.0026 to 0.0017). No recovery interval lies above zero in ROC AUC or below it in log loss, so the reading is no shift harm shown: the fall is the harder center rows (`t_family.csv`, `reading_ref`). Recovery is a lower bound, because the S1 windows come from earlier blocks with a lower dose, and its intervals reach +0.0028, between a third and a half of the fall. At T2 the TFMs' recovery is +0.0015 (0.0001 to 0.0031), where half of the S1 window is B1 standing in for T0. Of the seven models only TabPFN-3.5 has a T4 interval above zero (+0.0020, 0.0004 to 0.0037, unadjusted). Figure: [fig6_tiltc_reference.png](results/v2/figures/fig6_tiltc_reference.png).
- Family K (Amendment 4; `k_family.csv`, `k_companions.csv`, `k_datasets.csv`). The scores are the stored control S0 scores; the labels of 3.8 to 5.5 % of the rows of T4 (those above a threshold of the top feature, `k_datasets.csv`) are flipped, so no model was run. 5 of the 23 E+X datasets have no top feature and are out. The drift is strong: ROC AUC falls by 0.0478 (TFMs, interval -0.0633 to -0.0314) and 0.0428 (boosters, -0.0581 to -0.0293), log loss rises by 0.100 and 0.062, and the T4 prevalence ratio has median 1.006 (0.928 to 1.269), so it is mostly a change of P(y given x). The ROC AUC lead moves against the TFMs by 0.0030 (K1), and 7 of 18 datasets lie outside the margin; equivalence holds at 1.5 times the margin (unadjusted TOST p 0.022) and not at the margin. In log loss the TFMs lose more: K2 is +0.0323 (95 % interval 0.0091 to 0.0566), each TFM 0.0222 to 0.0411 above the booster mean, 11 of 18 datasets outside the margin, and no margin up to six times 0.009 gives equivalence (p 0.059 at six times). The boosters were tuned on log loss and the TFMs run on their defaults, which may account for part of K2. Without TabFM K1 is -0.0035 and K2 +0.0277.
- The lead change itself is +0.0016 (two-sided 95 % interval -0.0002 to 0.0034, p 0.062), about a fifth of the boosters' fall. 9 of 29 datasets lie outside the margin. Without TabFM it is +0.0014 (TOST p 0.0008, equivalent). Per model: TabFM +0.0021 (0.0002 to 0.0040), TabPFN-3.5 +0.0016 and TabICLv2 +0.0011 (intervals include zero). On the same 29 datasets and seeds the committed tilt gives E1 -0.0003.
- X is the arm that degrades: B1x against U lowers ROC AUC by 0.018 for the TFMs and 0.022 for the boosters and raises log loss by 0.043 and 0.051 (`x_tost.csv`). The TOST at the E margins shows no equivalence (X1 Holm 0.30, X2 0.34): X1's interval is wider than its margin band and X2's estimate sits near its margin.
- X2 is negative in both directions (up -0.0102, interval -0.0259 to 0.0016; down -0.0015). Leaving one dataset out moves p from 0.011 (madelon) to 0.074 (MiniBooNE, or hazelnut-spread-contaminant-detection), with the estimate near -0.007. Without TabFM X2 is -0.0101 (p 0.011).
- X2 includes a prior shift in training, since B1x's class mix differs from U's. After recalibrating the intercept on the fit's own earlier blocks, X2 at T4 is -0.0020 (plan version, p 0.20), -0.0016 (proxy) and -0.0007 (oracle intercept). At T3 the values are -0.0068 before and -0.0034 after the plan recalibration. Above the median extrapolation share (11 datasets) X2 is -0.0211 (p 0.014) and -0.0038 after recalibration (p 0.019); at or below it, -0.0045 and +0.0004 (`x_companions.csv`).
- Study C at 20,000 rows: TabPFN-3.5 +0.0163 (interval 0.0056 to 0.0254), TabICLv2 +0.0038 (-0.0007 to 0.0093), TabFM +0.0028 (-0.0157 to 0.0146). From 1,000 to 20,000 rows the lead changes by -0.0009 for TabPFN-3.5, -0.0053 for TabICLv2 and -0.0069 for TabFM (`model_tables.csv`). Without sf-police-incidents, the only dataset where it grows, C3 has p 0.0078.
- Log loss: the control lead is negative on 30 of 30 B2 datasets (TFMs better, -0.0175) and on 7, 8 and 9 of 9 Study C datasets at 1,000, 5,000 and 20,000 rows (`metric_check.csv`). The boosters were tuned on log loss and the TFMs run on their defaults, so the tuning favors the boosters. On the seven real streams under S0 the TFMs have the worse log loss on 5 (`real_streams_summary.csv`).
- Real streams (v1 Study A): the lead in ROC AUC is positive on 5 of 7 under S0 and 7 of 7 under S1; the TFMs have the worse log loss on 5 of 7 under S0 and 2 of 7 under S1.

### Cost of a refit

Median over datasets, B2 windows of 1,000 to 2,499 rows (20 datasets), in seconds per refit and per 1,000 rows predicted. Each row is one device and mode (`refresh_cost_v2.csv`); window size and strategy are never mixed.

| model | device and mode | fit | tuning | predict per 1,000 rows |
|---|---|---|---|---|
| CatBoost, fixed parameters | cpu | 0.26 | 0 | 0.0014 |
| CatBoost, re-tuned | cpu | 0.26 | 24.6 | 0.0015 |
| LightGBM, fixed parameters | cpu | 0.21 | 0 | 0.0058 |
| LightGBM, re-tuned | cpu | 0.20 | 26.0 | 0.0055 |
| XGBoost, fixed parameters | cpu | 0.12 | 0 | 0.0026 |
| XGBoost, re-tuned | cpu | 0.12 | 14.2 | 0.0023 |
| TabICLv2 | cpu | 0.13 | 0 | 3.3 |
| TabPFN-3.5 | cpu | 0.45 | 0 | 4.6 |
| TabFM | mps, one process | 0.03 | 0 | 16.2 |

On CPU a fit takes 0.1 to 0.5 s for boosters and TFMs alike; re-tuning a booster adds 14 to 26 s, and scoring 1,000 rows takes 3 to 5 s for TabICLv2 and TabPFN-3.5 and milliseconds for a booster. TabFM runs on another device and is not comparable. At 20,000 rows (9 datasets) re-tuning adds 132 to 546 s per booster, and scoring 1,000 rows takes 12.9 s (TabPFN-3.5) and 21.4 s (TabICLv2) on CPU; Study C boosters search up to 2,000 trees and TabICLv2 ran at batch size 1. The machine was shared and checkpoint times carry no clock stamps.

### Checks

The leakage counts are zero in B2, Study C, the center-tilt arm and its reference arm. Flagged and read: 43 cells with one distinct score in B2 (42 boosters on the extrapolation arms of kc1, equine-sinonasal-primary and cholera-tz-result, and one logistic regression cell on madelon); 27, 15, 2 and 4 single-seed cells near the AP floor in B2, Study C, the center-tilt arm and its reference arm; 3 center-tilt datasets with a mean prevalence above 0.51 (hazelnut-spread-contaminant-detection, madelon, jasmine), where label 1 is no longer the minority; 35 absent center-tilt checkpoints, all of cholera-tz-result (fails the gate, block minimum class 11).

TabFM's rescore of the stored control blocks differs from the stored scores by more than 1e-5 on 38 of 160 runs: 18 of 87 on seeds 0 to 2 (largest 0.0053 in a score) and 20 of 73 in the isolated processes of seeds 3 to 9 (tolerance 1e-2), the other six models on none (`sanity_b2_tiltc.csv`). The cause is not established. E1t without TabFM is +0.0014 and stays equivalent. The 1,120 center-tilt checkpoints ran at commit 6d73079; `drift_run_v2.py` and `drift_queue_v2.py` were extended afterwards for the reference arm, so the code hashes stored in those checkpoints no longer match these two files.

### Limits

- Concept drift is tested on one injected arm only (K): a label flip above a threshold of the top feature, a one-feature rule that trees learn natively, on the stale model (S0), at a dose chosen from a three-dataset pilot. It says nothing about adaptation or about drift that real data produce. A tilt at 20,000-row windows is not tested under the equivalence design (Amendment 2, item 8); Study C's committed tilt at 20,000 rows is an estimate only (+0.0014, interval -0.0009 to 0.0038; `window_size.csv`).
- Six of the nine Study C datasets are also in family E. The datasets are public, so pretraining exposure is not excluded (E1 without TabArena: p 0.0021, without reserve datasets 0.00015; E1t without TabArena: n 14, TOST p 0.148; `e_companions.csv`, `t_companions.csv`).
- Family T was designed after the family E results were read. Its direction was chosen from the stored control scores (the low z^2 half is the harder one); no score of the new arm was seen. It is a fourth Holm family, so the chance of at least one false rejection across the four is at most 0.20 (Bonferroni bound); with family K as a fifth it is at most 0.25. Study C is in the plan committed before any fit. The reference fit (Amendment 3) was also designed after the family T results were read.
- The plan's X population is the 23 E+X datasets. A table on all 30 datasets, where X2 read Holm 0.035, is kept as `x_family_30_not_planned.csv`.
- Prior shift. The T4 prevalence ratio against the control has median 1.32 (xup), 0.67 (xdown), 1.02 (committed tilt) and 0.97 (center tilt; range 0.68 to 1.17) (`prior_shift.csv`).
- The checkpoint carries the hash of the plan text it ran under, which shows the text the fit used, not when it was written.
- TabPFN-3.5 and TabFM weights are non-commercial (see Licenses); the predictions in the v2 checkpoints and every number derived from them fall under those licenses.

## Licenses

- Code: GPL-3.0, see `LICENSE`. This is the license of SmallDataBenchmarks, whose code this project imports at run time.
- Model weights carry their own licenses, separate from the code:

| Model | Weights |
|---|---|
| TabPFN-3.5 | Prior Labs license: non-commercial and non-production use only, outputs included |
| TabFM | `tabfm-non-commercial-v1.0` |
| TabICLv2 (checkpoint `tabicl-classifier-v2-20260212.ckpt`) | the model card of jingang/TabICL gives `bsd-3-clause` for the repository and does not name this checkpoint; see the model card |

  The TabPFN and TabFM predictions in the checkpoints, and every number derived from them, fall under those licenses. The results are a research benchmark.
- Datasets: Study B uses SDB's datasets. The Study A licenses are listed in SDB's `early_stopping_time_plan.md` (license check of 19 Nov 2026). himalaya and f1-dnf were run, but nothing derived from them is published (see "Study A scope" below).

## Readings where the plan was silent

- H1: a rejection is read as a different response only if the log error ratio and the lead move in opposite directions (a larger lead is a smaller ratio); only the sign of the ratio's estimate is read, as the plan words it.
- A test needs at least 8 non-zero differences, and the absolute differences must be distinct (the exact p-value is not exact with ties).
- Brier is the binary one, half of the benchmark's two-column value; ECE is the benchmark's top-label function.
- Check 3 compares each score with its floor on seed means (as SDB's check does) and on single seeds; concept arms are exempt.
- The dose slope is the slope of (arm lead minus control lead) on (arm dose minus control dose) over T1 to T4; the dose is the mean z^2 (covariate), the log odds of the prevalence (prior; the 0.5 arm lowers it) or the relabeled share (concept).
- The comparison with the benchmark uses its tabfm, tabpfn35, tabicl, catboost_logloss, lgbm_logloss and xgboost_logloss checkpoints; the table is given with and without banana, where the benchmark's XGBoost lost 0.19 PR AUC to its column-sampling artifact (plan 4.4).
- The lead-by-block figure leaves out hill-valley-with-noise, whose lead falls by 0.24 to 0.45 in the noise, swap and region arms.
- Study A scope: the plan names nine datasets, and all nine were run. The analysis, the tables and the figures show seven, since himalaya (the Himalayan Database license requires written consent for analyses) and f1-dnf (Ergast terms allow non-commercial use only) carry licenses that bar publishing numbers derived from them, as in SDB's early_stopping_time_plan.md. Their checkpoints stay local. Study B and every test of H1 to H5 are unaffected.
- The analysis script stops after the checks unless all of them pass; `--checks-reviewed` continues once the flagged lines have been read.
