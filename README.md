# Decomposing Historical-Reference NSE Threshold Flips and Imputation Effects in GEMS-GER v5

**Author:** Kenji Sato (phase-shift-research (independent)) · X: [@ks_iq404](https://x.com/ks_iq404)  
**Date:** 2026-12-31  
**License:** MIT (code, see `LICENSE`), CC BY 4.0 (text, tables, and aggregate JSON results, see `LICENSE-DATA.txt`)  
**External data:** Not redistributed here. Upstream GEMS-GER v5 (`GEMS-GER_data.zip`, Zenodo DOI `10.5281/zenodo.24277110`, 2026-11-16) is licensed under CC BY-NC-ND 4.0 and must be downloaded separately. Per-well derived metrics are also excluded from this repository.

## Summary

Evaluating groundwater level predictions across Germany in **GEMS-GER v5** (3,207 monitoring wells × 3 reference models × 521 test weeks, 2013-01-07 to 2022-12-26), switching the Nash–Sutcliffe Efficiency (NSE) denominator reference mean from the **classical test-period mean** (2013–2022) to the **pre-test historical period mean** (1991–2012) shifts the same predictions past the `NSE > 0.5` threshold on **13.8%–17.7%** of all wells:

1. **Same predictions, large jump in `NSE > 0.5` pass rates:** Switching from classical NSE to historical-reference NSE flips **+443 wells (13.8%, 95% bootstrap CI [12.7%, 15.1%])** for Single (CNN), **+569 wells (17.7%, [16.4%, 19.1%])** for Global DynOnly (LSTM), and **+522 wells (16.3%, [15.0%, 17.6%])** for Global DynStat (LSTM-MLP) from `<= 0.5` to `> 0.5`, with **0** downward flips in all three models (downward flips are algebraically impossible because $H = 1 - (1 - C)/(1 + r^2) \ge C$ where $r = |\mu_{\text{test}} - \mu_{\text{hist}}| / \sigma_{\text{test}}$).
2. **Mean-shift denominator inflation drives the flips; net imputation change is small:** **83.7%–84.9%** of flips occur in the upper two quartiles (Q3–Q4) of the shift ratio $r$. Dropping imputed weeks (where observed weeks correspond to `GWL_flag=True` as inferred from majority flag frequency in the script; test mean 0.95%, max 3.84%) and recalculating the historical mean leaves net flip counts nearly unchanged: Single `443 → 443` (well swaps: 7 all-only / 7 obs-only), DynOnly `569 → 571` (9 / 11), DynStat `522 → 517` (10 / 5).
3. **Zero-dynamics constant oracle passes 561 wells (17.5%):** Predicting the constant test-period mean (classical `NSE = 0` identically) yields historical-reference `NSE > 0.5` at **561 wells (17.5%)** and `NSE > 0.8` at **138 wells**. Note that most flips occur where $r \le 1$ (Single 320/443, DynOnly 439/569, DynStat 406/522). Among wells where a model passes historical-reference `NSE > 0.5`, Single **56**, DynOnly **52**, and DynStat **49** wells have classical `NSE < 0` (and lie at or below the constant test-mean oracle).

## Main Results (All 3,207 Wells, Including Imputed Weeks)

| Model | Classical `NSE > 0.5` | Historical-ref `NSE > 0.5` | Flips (`<=0.5 → >0.5`) | 95% CI (%) | Classical Median | Hist-ref Median | `NSE <= 0` Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single (CNN) | 1,233 (38.4%) | 1,676 (52.3%) | +443 (+13.8%) | [12.7, 15.1] | 0.380 | 0.518 | 910 → 414 (-496) |
| Global DynOnly | 712 (22.2%) | 1,281 (39.9%) | +569 (+17.7%) | [16.4, 19.1] | 0.306 | 0.440 | 960 → 481 (-479) |
| Global DynStat | 1,045 (32.6%) | 1,567 (48.9%) | +522 (+16.3%) | [15.0, 17.6] | 0.360 | 0.493 | 880 → 392 (-488) |

### Flip Concentration by Shift-Ratio Quartile (Q1 = smallest shift, Q4 = largest)
- **Single:** Q1=5, Q2=62, Q3=160, Q4=216 (Q3+Q4 = 376/443 = 84.9%)
- **DynOnly:** Q1=12, Q2=80, Q3=251, Q4=226 (Q3+Q4 = 477/569 = 83.8%)
- **DynStat:** Q1=12, Q2=73, Q3=220, Q4=217 (Q3+Q4 = 437/522 = 83.7%)

### Pairwise Model Pass-Count Gaps vs. Median Gaps
- **`NSE > 0.5` pass-count gaps shrink:**
  - Single vs. DynOnly: classical `521` → historical-ref `395` (`-126`)
  - Single vs. DynStat: classical `188` → historical-ref `109` (`-79`)
  - DynStat vs. DynOnly: classical `333` → historical-ref `286` (`-47`)
- **Median NSE gaps expand in 2 of 3 pairs (do not shrink uniformly):**
  - Single − DynOnly: classical `0.0741` → historical-ref `0.0786` (expanded)
  - Single − DynStat: classical `0.0201` → historical-ref `0.0253` (expanded)
  - DynStat − DynOnly: classical `0.0540` → historical-ref `0.0533` (nearly unchanged)
- Within-well winning model disagreements: `0 / 3,207` (invariant under denominator scaling).

## Verification and Reproduction

Both scripts use **only the Python standard library** (no third-party packages or network access).

1. Download `GEMS-GER_data.zip` from Zenodo (`https://zenodo.org/records/24277110`, v5, 2026-11-16, CC BY-NC-ND 4.0) and place it at `data/GEMS-GER_data.zip`.
   - Verified SHA-256: `73ea562fc3d18a7cac8c7a45afb74b80dea92515fa49aafef5daa961c30a9825` (337,870,429 bytes)
2. Run the scripts in order:

```bash
python3 code/analyze_gems_stdlib.py
python3 code/chance_control.py
```

Note: `code/analyze_gems_stdlib.py` generates `results/per_well_metrics.csv` locally (used by `code/chance_control.py`), which is intentionally excluded from this repository to respect the upstream CC BY-NC-ND 4.0 license.

Built-in checks:
- **Upstream v5 CSV verification:** Across all 3,207 wells × 3 models, historical-reference NSE matches the official v5 score CSVs within `max_abs_diff <= 1.93e-12` (`0` wells with diff `> 1e-10`). (Note: neither script opens `GEMS_GER_scores.pdf`.)
- **Two-formula cross-check:** Direct NSE computation vs. algebraic decomposition (`SS_hist = SS_test + n*(mu_test - mu_hist)^2`) agrees within `1.01e-12` (all weeks; measured `1.0005e-12`), `8.38e-13` (observed-only, fixed reference; measured `8.3800e-13`), and `8.37e-13` (observed-only, recalculated reference; measured `8.3622e-13`).
- **Bootstrap CIs:** 1,000 well-level resamples with fixed seed `20261230` (`results/chance_control.json`). These ignore spatial correlation among neighboring wells, so intervals may be optimistic.
- **Input hash note:** Scripts do not enforce an automatic SHA-256 check on `GEMS-GER_data.zip`; verify the hash manually before running.

## Limitations

- Analysis is limited to the 3 reference models and 3,207 German wells in GEMS-GER v5 (test window 2013–2022).
- The algebraic relation $H = 1 - (1 - C)/(1 + r^2)$ explains why downward flips cannot occur and partly drives concentration in upper shift-ratio quartiles.
- Imputed-week exclusion infers observed rows (`GWL_flag=True`) by majority flag frequency over the first 50 wells rather than validating against an explicit upstream schema table.
- Well-level bootstrap CIs treat wells as independent and do not account for spatial correlation.
- The constant test-mean oracle (`NSE = 0` classically) is a theoretical baseline illustrating denominator inflation, not a deployable forecast.
- Raw GEMS-GER v5 data and per-well derived tables are not redistributed due to CC BY-NC-ND 4.0 licensing.
- Practical implication: keeping both **classical NSE** and **historical-reference NSE** reported side-by-side prevents level-shift inflation from obscuring dynamic skill and `NSE > 0.5` pass-count gaps.

## Related Work

- Ohmer et al. (2026). *GEMS-GER: A dataset of groundwater levels, environment, meteorology, and site properties for Germany*, Earth System Science Data 18, 77 (`https://essd.copernicus.org/articles/18/77/2026/`). Zenodo v5 (`https://zenodo.org/records/24277110`, DOI `10.5281/zenodo.24277110`, following GitHub `KITHydrogeology/GEMS-GER` Issue #2) **already reports both classical and historical-reference NSE side-by-side**. The additional contribution here is quantifying `NSE > 0.5` pass-count flips, separating mean-shift vs. imputation effects (including well swaps), documenting the constant test-mean oracle baseline, and contrasting pass-count gaps with median gaps.

## AI Assistance Disclosure

AI coding and research assistants (Antigravity Gemini Helium, OpenAI Codex, and Anthropic Claude) were used for literature checks, script drafting, and independent pre-publication auditing. All aggregate numbers are reproduced from the official Zenodo v5 archive using `code/analyze_gems_stdlib.py` and `code/chance_control.py` (Python standard library only).
