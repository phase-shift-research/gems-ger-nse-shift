import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "data" / "GEMS-GER_data.zip"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("single", 2, "model_performance/model_performance_single.csv"),
    ("dynonly", 3, "model_performance/model_performance_global_dynonly.csv"),
    ("dynstat", 4, "model_performance/model_performance_global_dynstat.csv"),
]

def mean(xs):
    return sum(xs) / len(xs)

def median(xs):
    return statistics.median(xs)

def nse_direct(ys, ps, mu):
    num = 0.0
    den = 0.0
    for y, p in zip(ys, ps):
        d = p - y
        num += d * d
        e = y - mu
        den += e * e
    if den == 0.0:
        return math.nan
    return 1.0 - num / den

def nse_decomp(nse_cls, ss_test, n, mu_test, mu_ref):
    diff = mu_test - mu_ref
    ss_hist = ss_test + n * diff * diff
    if ss_hist == 0.0:
        return math.nan
    return 1.0 - (1.0 - nse_cls) * (ss_test / ss_hist)

def spearman(xs, ys):
    n = len(xs)
    def ranks(vs):
        idx = sorted(range(n), key=lambda i: vs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vs[idx[j + 1]] == vs[idx[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx = ranks(xs)
    ry = ranks(ys)
    mx = mean(rx)
    my = mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx == 0.0 or dy == 0.0:
        return math.nan
    return num / math.sqrt(dx * dy)

def quantiles(vals, qs):
    s = sorted(vals)
    n = len(s)
    out = []
    for q in qs:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out.append(s[lo] * (1.0 - frac) + s[hi] * frac)
    return out

def main():
    print("Opening zip:", ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        # 1. Load official performance CSVs
        official = {}
        for m, _, path in MODELS:
            with z.open(path) as f:
                rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
                official[m] = {row["ID"]: float(row["NSE"]) for row in rdr}
            print(f"Loaded official {m}: {len(official[m])} wells")

        # 2. Stream median_predictions.csv.gz grouped by well ID
        preds = {}
        with z.open("model_performance/median_predictions.csv.gz") as f:
            with gzip.GzipFile(fileobj=f) as gf:
                rdr = csv.reader(io.TextIOWrapper(gf, encoding="utf-8"))
                header = next(rdr)
                print("median_predictions header:", header)
                for row in rdr:
                    wid = row[0]
                    entry = preds.get(wid)
                    if entry is None:
                        entry = ([], [], [], [])  # dates, single, dynonly, dynstat
                        preds[wid] = entry
                    entry[0].append(row[1])
                    entry[1].append(float(row[2]))
                    entry[2].append(float(row[3]))
                    entry[3].append(float(row[4]))
        print(f"Loaded median predictions: {len(preds)} wells")

        well_ids = sorted(preds.keys(), key=lambda s: int(s.split("_")[1]))

        flag_true_total = 0
        flag_false_total = 0
        flag_other_total = 0

        # Pre-pass: confirm GWL_flag meaning across first 50 wells
        for wid in well_ids[:50]:
            with z.open(f"dynamic/{wid}.csv") as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                hdr = next(rdr)
                fi = hdr.index("GWL_flag")
                for row in rdr:
                    v = row[fi].strip()
                    if v == "True":
                        flag_true_total += 1
                    elif v == "False":
                        flag_false_total += 1
                    else:
                        flag_other_total += 1
        print(f"First 50 wells GWL_flag: True={flag_true_total}, False={flag_false_total}, other={flag_other_total}")
        # Observed is the majority flag value
        obs_str = "True" if flag_true_total >= flag_false_total else "False"
        print(f"Using observed flag = '{obs_str}'")

        rows = []
        max_err_decomp_all = 0.0
        max_err_decomp_obs_fixed = 0.0
        max_err_decomp_obs_recalc = 0.0
        n_missing_dates = 0

        for idx, wid in enumerate(well_ids):
            if idx % 500 == 0:
                print(f"Processing {idx}/{len(well_ids)} ({wid}) ...")
            dates_p, p_single, p_dynonly, p_dynstat = preds[wid]
            p_map = {"single": p_single, "dynonly": p_dynonly, "dynstat": p_dynstat}

            hist_y = []
            hist_y_obs = []
            test_dict = {}
            with z.open(f"dynamic/{wid}.csv") as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                hdr = next(rdr)
                gi = hdr.index("GWL")
                fi = hdr.index("GWL_flag")
                for row in rdr:
                    dstr = row[0].strip()
                    yv = float(row[gi])
                    is_obs = (row[fi].strip() == obs_str)
                    if "1991-01-01" <= dstr <= "2012-12-31":
                        hist_y.append(yv)
                        if is_obs:
                            hist_y_obs.append(yv)
                    if "2013-01-01" <= dstr <= "2022-12-31":
                        test_dict[dstr] = (yv, is_obs)

            y_all = []
            obs_mask = []
            for dstr in dates_p:
                item = test_dict.get(dstr)
                if item is None:
                    n_missing_dates += 1
                    raise RuntimeError(f"Missing date {dstr} in {wid}")
                y_all.append(item[0])
                obs_mask.append(item[1])

            n_test = len(y_all)
            y_obs = [y for y, o in zip(y_all, obs_mask) if o]
            n_obs_test = len(y_obs)
            n_imp_test = n_test - n_obs_test
            n_hist = len(hist_y)
            n_obs_hist = len(hist_y_obs)

            mu_hist_all = mean(hist_y)
            mu_hist_obs = mean(hist_y_obs) if n_obs_hist > 0 else math.nan
            mu_test_all = mean(y_all)
            ss_test_all = sum((y - mu_test_all) ** 2 for y in y_all)
            ss_hist_all = sum((y - mu_hist_all) ** 2 for y in y_all)
            sd_test_all = math.sqrt(ss_test_all / n_test) if n_test > 0 else math.nan
            shift_all = mu_test_all - mu_hist_all
            shift_ratio = abs(shift_all) / sd_test_all if sd_test_all > 0 else math.nan

            if n_obs_test >= 2:
                mu_test_obs = mean(y_obs)
                ss_test_obs = sum((y - mu_test_obs) ** 2 for y in y_obs)
            else:
                mu_test_obs = math.nan
                ss_test_obs = 0.0

            rec = {
                "ID": wid,
                "n_test": n_test,
                "n_obs_test": n_obs_test,
                "n_imp_test": n_imp_test,
                "imp_frac_test": n_imp_test / n_test,
                "n_hist": n_hist,
                "n_obs_hist": n_obs_hist,
                "n_imp_hist": n_hist - n_obs_hist,
                "mu_hist_all": mu_hist_all,
                "mu_hist_obs": mu_hist_obs,
                "mu_test_all": mu_test_all,
                "mu_test_obs": mu_test_obs,
                "sd_test_all": sd_test_all,
                "shift_all": shift_all,
                "shift_ratio": shift_ratio,
                "ss_test_all": ss_test_all,
                "ss_hist_all": ss_hist_all,
                "denom_ratio": ss_hist_all / ss_test_all if ss_test_all > 0 else math.nan,
            }

            for m, _, _ in MODELS:
                ps = p_map[m]
                nc = nse_direct(y_all, ps, mu_test_all)
                nh = nse_direct(y_all, ps, mu_hist_all)
                nh_b = nse_decomp(nc, ss_test_all, n_test, mu_test_all, mu_hist_all)
                if math.isfinite(nh) and math.isfinite(nh_b):
                    max_err_decomp_all = max(max_err_decomp_all, abs(nh - nh_b))

                if n_obs_test >= 2 and ss_test_obs > 0:
                    ps_obs = [p for p, o in zip(ps, obs_mask) if o]
                    nco = nse_direct(y_obs, ps_obs, mu_test_obs)
                    nhof = nse_direct(y_obs, ps_obs, mu_hist_all)
                    nhof_b = nse_decomp(nco, ss_test_obs, n_obs_test, mu_test_obs, mu_hist_all)
                    if math.isfinite(nhof) and math.isfinite(nhof_b):
                        max_err_decomp_obs_fixed = max(max_err_decomp_obs_fixed, abs(nhof - nhof_b))
                    nhor = nse_direct(y_obs, ps_obs, mu_hist_obs) if math.isfinite(mu_hist_obs) else math.nan
                    nhor_b = nse_decomp(nco, ss_test_obs, n_obs_test, mu_test_obs, mu_hist_obs) if math.isfinite(mu_hist_obs) else math.nan
                    if math.isfinite(nhor) and math.isfinite(nhor_b):
                        max_err_decomp_obs_recalc = max(max_err_decomp_obs_recalc, abs(nhor - nhor_b))
                else:
                    nco = nhof = nhor = math.nan

                rec[f"{m}_off_nse"] = official[m][wid]
                rec[f"{m}_nse_cls_all"] = nc
                rec[f"{m}_nse_hist_all"] = nh
                rec[f"{m}_delta_all"] = nh - nc
                rec[f"{m}_nse_cls_obs"] = nco
                rec[f"{m}_nse_hist_obs_fixed"] = nhof
                rec[f"{m}_nse_hist_obs_recalc"] = nhor
                rec[f"{m}_rmse_all"] = math.sqrt(mean([(p - y) ** 2 for y, p in zip(y_all, ps)]))
                rec[f"{m}_bias_all"] = mean([p - y for y, p in zip(y_all, ps)])

            rows.append(rec)

        # Save per-well CSV (local only; do not redistribute per CC BY-NC-ND)
        out_csv = OUT_DIR / "per_well_metrics.csv"
        fieldnames = list(rows[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        # Aggregate summary
        n_w = len(rows)
        imp_fracs = [r["imp_frac_test"] for r in rows]
        shift_ratios = [r["shift_ratio"] for r in rows]
        q_edges = quantiles(shift_ratios, [0.0, 0.25, 0.5, 0.75, 1.0])
        p90 = quantiles(shift_ratios, [0.9])[0]

        def q_label(sr):
            if sr <= q_edges[1]:
                return "Q1"
            if sr <= q_edges[2]:
                return "Q2"
            if sr <= q_edges[3]:
                return "Q3"
            return "Q4"

        summary = {
            "n_wells": n_w,
            "obs_flag_value": obs_str,
            "n_missing_dates": n_missing_dates,
            "decomp_max_abs_err": {
                "all": max_err_decomp_all,
                "obs_fixed": max_err_decomp_obs_fixed,
                "obs_recalc": max_err_decomp_obs_recalc,
            },
            "imputation_stats": {
                "wells_with_any_imp_test": sum(1 for r in rows if r["n_imp_test"] > 0),
                "mean_imp_frac_test": mean(imp_fracs),
                "max_imp_frac_test": max(imp_fracs),
                "max_n_imp_test": max(r["n_imp_test"] for r in rows),
                "wells_with_any_imp_hist": sum(1 for r in rows if r["n_imp_hist"] > 0),
            },
            "shift_ratio_quantiles": {
                "q0": q_edges[0], "q25": q_edges[1], "q50": q_edges[2],
                "q75": q_edges[3], "p90": p90, "q100": q_edges[4],
            },
            "official_check": {},
            "models": {},
        }

        for m, _, _ in MODELS:
            diffs_hist = [abs(r[f"{m}_nse_hist_all"] - r[f"{m}_off_nse"]) for r in rows]
            diffs_cls = [abs(r[f"{m}_nse_cls_all"] - r[f"{m}_off_nse"]) for r in rows]
            summary["official_check"][m] = {
                "max_abs_diff_vs_hist_all": max(diffs_hist),
                "n_diff_gt_1e_10_vs_hist": sum(1 for d in diffs_hist if d > 1e-10),
                "n_diff_gt_0_01_vs_hist": sum(1 for d in diffs_hist if d > 0.01),
                "max_abs_diff_vs_cls_all": max(diffs_cls),
                "n_diff_gt_0_01_vs_cls": sum(1 for d in diffs_cls if d > 0.01),
            }

            c_all = [r[f"{m}_nse_cls_all"] for r in rows]
            h_all = [r[f"{m}_nse_hist_all"] for r in rows]
            c_obs = [r[f"{m}_nse_cls_obs"] for r in rows]
            h_of = [r[f"{m}_nse_hist_obs_fixed"] for r in rows]
            h_or = [r[f"{m}_nse_hist_obs_recalc"] for r in rows]
            deltas = [r[f"{m}_delta_all"] for r in rows]

            flips_all = [(r[f"{m}_nse_cls_all"] <= 0.5 and r[f"{m}_nse_hist_all"] > 0.5) for r in rows]
            flips_obs_r = [(r[f"{m}_nse_cls_obs"] <= 0.5 and r[f"{m}_nse_hist_obs_recalc"] > 0.5) for r in rows]
            flips_obs_f = [(r[f"{m}_nse_cls_obs"] <= 0.5 and r[f"{m}_nse_hist_obs_fixed"] > 0.5) for r in rows]

            q_flips = {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
            q_totals = {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
            for r, fl in zip(rows, flips_all):
                ql = q_label(r["shift_ratio"])
                q_totals[ql] += 1
                if fl:
                    q_flips[ql] += 1

            flip_srs = [r["shift_ratio"] for r, fl in zip(rows, flips_all) if fl]
            nonflip_srs = [r["shift_ratio"] for r, fl in zip(rows, flips_all) if not fl]

            # Check flips in top 10% shift ratio
            flips_top10 = sum(1 for r, fl in zip(rows, flips_all) if fl and r["shift_ratio"] >= p90)
            # Check imputation-only differences in pass status
            cls_imp_changed = sum(1 for c1, c2 in zip(c_all, c_obs) if (c1 > 0.5) != (c2 > 0.5))
            hist_imp_changed_f = sum(1 for h1, h2 in zip(h_all, h_of) if (h1 > 0.5) != (h2 > 0.5))
            hist_imp_changed_r = sum(1 for h1, h2 in zip(h_all, h_or) if (h1 > 0.5) != (h2 > 0.5))
            flips_in_imp = sum(1 for r, fl in zip(rows, flips_all) if fl and r["n_imp_test"] > 0)
            flips_in_noimp = sum(1 for r, fl in zip(rows, flips_all) if fl and r["n_imp_test"] == 0)

            summary["models"][m] = {
                "nse_cls_all": {
                    "min": min(c_all), "mean": mean(c_all), "median": median(c_all), "max": max(c_all),
                    "gt_0_5": sum(1 for v in c_all if v > 0.5),
                    "gt_0_8": sum(1 for v in c_all if v > 0.8),
                    "le_0": sum(1 for v in c_all if v <= 0.0),
                },
                "nse_hist_all": {
                    "min": min(h_all), "mean": mean(h_all), "median": median(h_all), "max": max(h_all),
                    "gt_0_5": sum(1 for v in h_all if v > 0.5),
                    "gt_0_8": sum(1 for v in h_all if v > 0.8),
                    "le_0": sum(1 for v in h_all if v <= 0.0),
                },
                "nse_cls_obs": {
                    "mean": mean(c_obs), "median": median(c_obs),
                    "gt_0_5": sum(1 for v in c_obs if v > 0.5),
                    "le_0": sum(1 for v in c_obs if v <= 0.0),
                },
                "nse_hist_obs_fixed": {
                    "mean": mean(h_of), "median": median(h_of),
                    "gt_0_5": sum(1 for v in h_of if v > 0.5),
                    "le_0": sum(1 for v in h_of if v <= 0.0),
                },
                "nse_hist_obs_recalc": {
                    "mean": mean(h_or), "median": median(h_or),
                    "gt_0_5": sum(1 for v in h_or if v > 0.5),
                    "le_0": sum(1 for v in h_or if v <= 0.0),
                },
                "delta_nse_all": {
                    "min": min(deltas), "mean": mean(deltas), "median": median(deltas),
                    "p90": quantiles(deltas, [0.9])[0], "max": max(deltas),
                    "n_gt_0_05": sum(1 for v in deltas if v > 0.05),
                    "n_gt_0_10": sum(1 for v in deltas if v > 0.10),
                    "n_gt_0_20": sum(1 for v in deltas if v > 0.20),
                },
                "flips_all": {
                    "pass_up_0_5": sum(flips_all),
                    "pass_up_pct_of_wells": 100.0 * sum(flips_all) / n_w,
                    "pass_dn_0_5": sum(1 for c, h in zip(c_all, h_all) if c > 0.5 and h <= 0.5),
                    "neg_to_pos_0": sum(1 for c, h in zip(c_all, h_all) if c <= 0.0 and h > 0.0),
                    "to_gt_0_8": sum(1 for c, h in zip(c_all, h_all) if c <= 0.8 and h > 0.8),
                },
                "flips_obs": {
                    "pass_up_0_5_fixed_hist": sum(flips_obs_f),
                    "pass_up_0_5_recalc_hist": sum(flips_obs_r),
                    "pass_dn_0_5_recalc_hist": sum(1 for c, h in zip(c_obs, h_or) if c > 0.5 and h <= 0.5),
                    "in_both_all_and_obs_recalc": sum(1 for a, b in zip(flips_all, flips_obs_r) if a and b),
                    "in_all_only": sum(1 for a, b in zip(flips_all, flips_obs_r) if a and not b),
                    "in_obs_recalc_only": sum(1 for a, b in zip(flips_all, flips_obs_r) if (not a) and b),
                },
                "imputation_effect": {
                    "cls_pass_changed_by_imp": cls_imp_changed,
                    "hist_pass_changed_by_imp_fixed": hist_imp_changed_f,
                    "hist_pass_changed_by_imp_recalc": hist_imp_changed_r,
                    "flips_in_imp_wells": flips_in_imp,
                    "flips_in_noimp_wells": flips_in_noimp,
                },
                "shift_concentration": {
                    "quartile_flips": q_flips,
                    "quartile_totals": q_totals,
                    "flips_in_top10pct": flips_top10,
                    "med_shift_ratio_flip": median(flip_srs) if flip_srs else math.nan,
                    "med_shift_ratio_nonflip": median(nonflip_srs) if nonflip_srs else math.nan,
                },
                "spearman_cls_vs_hist_all": spearman(c_all, h_all),
            }

        # Within-well winner difference between classical and histref
        w_diff = 0
        for r in rows:
            cls_scores = [r["single_nse_cls_all"], r["dynonly_nse_cls_all"], r["dynstat_nse_cls_all"]]
            hist_scores = [r["single_nse_hist_all"], r["dynonly_nse_hist_all"], r["dynstat_nse_hist_all"]]
            if cls_scores.index(max(cls_scores)) != hist_scores.index(max(hist_scores)):
                w_diff += 1
        summary["within_well_winner_diff"] = w_diff

        out_json = OUT_DIR / "summary.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n=== SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
