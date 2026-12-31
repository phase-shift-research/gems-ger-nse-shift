import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_CSV = ROOT / "results" / "per_well_metrics.csv"
OUT_JSON = ROOT / "results" / "chance_control.json"

def main():
    with open(IN_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    # 1. Constant dummy baseline: predict y_test_mean (oracle level, zero dynamics)
    # Classical NSE(y_test_mean) = 0 identically.
    # Historical-ref NSE(y_test_mean) = 1 - SS_test / SS_hist = shift_ratio^2 / (1 + shift_ratio^2)
    dummy_test_mean_hist_nse = []
    for r in rows:
        ss_t = float(r["ss_test_all"])
        ss_h = float(r["ss_hist_all"])
        val = 1.0 - (ss_t / ss_h) if ss_h > 0 else math.nan
        dummy_test_mean_hist_nse.append(val)

    # Count how many wells pass NSE > 0.5 with a ZERO-DYNAMICS constant forecast (test mean)!
    dummy_gt_0_5 = sum(1 for v in dummy_test_mean_hist_nse if v > 0.5)
    dummy_gt_0_8 = sum(1 for v in dummy_test_mean_hist_nse if v > 0.8)
    dummy_gt_0_0 = sum(1 for v in dummy_test_mean_hist_nse if v > 0.0)

    # Algebraic verification: val > 0.5 <=> shift_ratio > 1.0
    sr_gt_1 = sum(1 for r in rows if float(r["shift_ratio"]) > 1.0)

    # 2. Check how many of the actual model "flips" (cls<=0.5 < hist) occur in wells
    # where even the constant oracle test mean achieves hist NSE > 0.5 (shift_ratio > 1)
    # vs wells where 0 < shift_ratio <= 1.
    models_detail = {}
    rng = random.Random(20261230)
    B = 1000

    for m in ["single", "dynonly", "dynstat"]:
        flips = []
        flip_in_sr_gt_1 = 0
        flip_in_sr_le_1 = 0
        cls_pass = []
        hist_pass = []
        cls_vals = []
        hist_vals = []
        for r, d_nse in zip(rows, dummy_test_mean_hist_nse):
            c = float(r[f"{m}_nse_cls_all"])
            h = float(r[f"{m}_nse_hist_all"])
            sr = float(r["shift_ratio"])
            fl = 1 if (c <= 0.5 and h > 0.5) else 0
            flips.append(fl)
            cls_pass.append(1 if c > 0.5 else 0)
            hist_pass.append(1 if h > 0.5 else 0)
            cls_vals.append(c)
            hist_vals.append(h)
            if fl:
                if sr > 1.0:
                    flip_in_sr_gt_1 += 1
                else:
                    flip_in_sr_le_1 += 1

        # Bootstrap 95% CI for flip count & flip rate (%) & median delta
        boot_rates = []
        boot_med_diffs = []
        for _ in range(B):
            idxs = [rng.randrange(n) for _ in range(n)]
            boot_rates.append(100.0 * sum(flips[i] for i in idxs) / n)
            boot_med_diffs.append(
                statistics.median([hist_vals[i] for i in idxs])
                - statistics.median([cls_vals[i] for i in idxs])
            )
        boot_rates.sort()
        boot_med_diffs.sort()

        models_detail[m] = {
            "flip_count": sum(flips),
            "flip_rate_pct": 100.0 * sum(flips) / n,
            "flip_rate_ci95_pct": [boot_rates[int(0.025 * B)], boot_rates[int(0.975 * B)]],
            "median_gain": statistics.median(hist_vals) - statistics.median(cls_vals),
            "median_gain_ci95": [boot_med_diffs[int(0.025 * B)], boot_med_diffs[int(0.975 * B)]],
            "flip_in_shift_ratio_gt_1": flip_in_sr_gt_1,
            "flip_in_shift_ratio_le_1": flip_in_sr_le_1,
            "hist_pass_at_or_below_dummy_test_mean": sum(
                1 for r, d_nse in zip(rows, dummy_test_mean_hist_nse)
                if float(r[f"{m}_nse_hist_all"]) > 0.5 and float(r[f"{m}_nse_hist_all"]) <= d_nse
            ),
            "pass_only_below_dummy_test_mean": sum(
                1 for r, d_nse in zip(rows, dummy_test_mean_hist_nse)
                if float(r[f"{m}_nse_hist_all"]) > 0.5 and float(r[f"{m}_nse_hist_all"]) < d_nse
            ),
        }

    # 3. Model pairwise comparison gap (Single vs DynOnly, Single vs DynStat)
    def gap_summary(m1, m2):
        g_cls = sum(1 for r in rows if float(r[f"{m1}_nse_cls_all"]) > 0.5) - sum(1 for r in rows if float(r[f"{m2}_nse_cls_all"]) > 0.5)
        g_hist = sum(1 for r in rows if float(r[f"{m1}_nse_hist_all"]) > 0.5) - sum(1 for r in rows if float(r[f"{m2}_nse_hist_all"]) > 0.5)
        med_g_cls = statistics.median([float(r[f"{m1}_nse_cls_all"]) for r in rows]) - statistics.median([float(r[f"{m2}_nse_cls_all"]) for r in rows])
        med_g_hist = statistics.median([float(r[f"{m1}_nse_hist_all"]) for r in rows]) - statistics.median([float(r[f"{m2}_nse_hist_all"]) for r in rows])
        return {
            "pass_gap_cls": g_cls,
            "pass_gap_hist": g_hist,
            "pass_gap_change": g_hist - g_cls,
            "median_gap_cls": med_g_cls,
            "median_gap_hist": med_g_hist,
        }

    out = {
        "n_wells": n,
        "bootstrap_iters": B,
        "bootstrap_seed": 20261230,
        "dummy_constant_test_mean": {
            "hist_nse_median": statistics.median(dummy_test_mean_hist_nse),
            "hist_nse_mean": sum(dummy_test_mean_hist_nse) / n,
            "hist_nse_gt_0_0": dummy_gt_0_0,
            "hist_nse_gt_0_5": dummy_gt_0_5,
            "hist_nse_gt_0_5_pct": 100.0 * dummy_gt_0_5 / n,
            "hist_nse_gt_0_8": dummy_gt_0_8,
            "check_shift_ratio_gt_1": sr_gt_1,
        },
        "models": models_detail,
        "pairwise_gaps": {
            "single_vs_dynonly": gap_summary("single", "dynonly"),
            "single_vs_dynstat": gap_summary("single", "dynstat"),
            "dynstat_vs_dynonly": gap_summary("dynstat", "dynonly"),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
