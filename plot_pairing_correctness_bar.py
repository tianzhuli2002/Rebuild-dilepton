#!/usr/bin/env python3
"""
Plot grouped baseline vs chi2 correctness from an explicit list of histogram names.

Edit the `mapping` dict below to list categories and the exact histogram names
in your ROOT file for baseline and chi2.

Example mapping keys might be: "all", "2jets", "3jets", "5plus", etc.

Usage:
  python plot_pairing_correctness_bar.py /eos/user/l/leet/Rebuild/output_histograms/ttll_Njobs_1000_jobIndex_208.root output.png
Notes:
- Do NOT include the ROOT cycle suffix like ";1" in histogram names.
- The script attempts common heuristics to extract (correct, total) from each TH1.
  If your histograms use a different convention, adjust extract_counts_from_hist().

"""

import sys
import numpy as np
import uproot
import matplotlib.pyplot as plt
from collections import OrderedDict

# ----------------- USER EDIT: provide mapping of categories -> (baseline_hist, chi2_hist) -------------
# Put the exact histogram names as they appear in the ROOT file (without ;1).
mapping = OrderedDict([
    ("all",   ("NOSYS/baseline_pairing_correct_ttll_signal_fully_matched",
               "NOSYS/chisquared_pairing_correct_all_ttll_signal_fully_matched")),
    ("2jets", ("NOSYS/baseline_pairing_correct_ttll_signal_fully_matched_2jets",
               "NOSYS/chisquared_pairing_correct_all_ttll_signal_fully_matched_2jets")),
    ("3jets", ("NOSYS/baseline_pairing_correct_ttll_signal_fully_matched_3jets",
               "NOSYS/chisquared_pairing_correct_all_ttll_signal_fully_matched_3jets")),
    ("4jets", ("NOSYS/baseline_pairing_correct_ttll_signal_fully_matched_4jets",
               "NOSYS/chisquared_pairing_correct_all_ttll_signal_fully_matched_4jets")),
    ("5plus", ("NOSYS/baseline_pairing_correct_ttll_signal_fully_matched_5plusjets",
               "NOSYS/chisquared_pairing_correct_all_ttll_signal_fully_matched_5plusjets")),
])
# ----------------------------------------------------------------------------------------------------
def extract_counts_from_hist(h):
    """
    Heuristic extraction for your 3-bin histograms with bin centers [-1,0,1].
    Returns (correct_value, total_value, is_fraction_flag).
    Behavior:
      - nbins == 1: same fallback as before.
      - nbins == 2: treat bin1=wrong, bin2=correct (total=sum).
      - nbins == 3: IGNORE bin0 (no-truth). Take correct = bin2 (index 2),
                    total = bin1 + bin2 (numpy indices 1 and 2).
      - nbins > 3: fallback heuristics as before.
    """
    vals, edges = h.to_numpy()
    vals = np.asarray(vals, dtype=float)
    nbins = len(vals)
    total = np.nansum(vals)

    if nbins == 0:
        return (np.nan, np.nan, False)
    if nbins == 1:
        v = vals[0]
        if 0.0 <= v <= 1.0:
            return (v, 1.0, True)
        else:
            return (v, v, False)
    if nbins == 2:
        correct = vals[1]
        total = np.nansum(vals)
        return (correct, total, False)
    if nbins == 3:
        # Specific handling for your layout: bin0 = no-truth, bin1=wrong, bin2=correct
        correct = vals[2]
        total = vals[1] + vals[2]  # ignore the no-truth bin (vals[0])
        return (correct, total, False)
    # nbins > 3 (fallback)
    if np.isclose(total, 1.0, rtol=1e-3, atol=1e-6):
        return (vals[-1], 1.0, True)
    if vals[1] > 0:
        return (vals[1], total, False)
    return (vals[-1], total, False)

def read_all_counts(root_file, mapping):
    results = OrderedDict()
    with uproot.open(root_file) as f:
        #folder = f["NOSYS"]
        keys = set([k.split(";")[0] for k in f.keys()])
        for cat, (bname, cname) in mapping.items():
            bkey = bname if bname in keys else None
            ckey = cname if cname in keys else None
            bas_tuple = (np.nan, np.nan, False)
            chi_tuple = (np.nan, np.nan, False)
            if bkey:
                try:
                    bas_h = f[bkey]
                    bas_tuple = extract_counts_from_hist(bas_h)
                except Exception as e:
                    bas_tuple = (np.nan, np.nan, False)
            if ckey:
                try:
                    chi_h = f[ckey]
                    chi_tuple = extract_counts_from_hist(chi_h)
                except Exception as e:
                    chi_tuple = (np.nan, np.nan, False)
            results[cat] = {"baseline_key": bkey, "chi2_key": ckey,
                            "baseline": bas_tuple, "chi2": chi_tuple}
    return results

def build_plot_data(summary):
    cats = list(summary.keys())
    baseline_fracs = []
    chi2_fracs = []
    counts = []
    warnings = []
    for cat in cats:
        bas_correct, bas_total, bas_is_frac = summary[cat]["baseline"]
        chi_correct, chi_total, chi_is_frac = summary[cat]["chi2"]

        frac_bas = np.nan
        frac_chi = np.nan
        cnt = 0

        if not np.isnan(bas_correct):
            if bas_is_frac:
                frac_bas = bas_correct
            else:
                if bas_total and bas_total > 0:
                    frac_bas = bas_correct / bas_total
                    cnt = int(bas_total)
                else:
                    frac_bas = np.nan
            if frac_bas is not None and not np.isnan(frac_bas) and (frac_bas < 0 or frac_bas > 1.001):
                warnings.append(f"baseline fraction out of [0,1] for {cat}: {frac_bas}")

        if not np.isnan(chi_correct):
            if chi_is_frac:
                frac_chi = chi_correct
            else:
                if chi_total and chi_total > 0:
                    frac_chi = chi_correct / chi_total
                    cnt = cnt or int(chi_total)
                else:
                    frac_chi = np.nan
            if frac_chi is not None and not np.isnan(frac_chi) and (frac_chi < 0 or frac_chi > 1.001):
                warnings.append(f"chi2 fraction out of [0,1] for {cat}: {frac_chi}")

        baseline_fracs.append(frac_bas)
        chi2_fracs.append(frac_chi)
        counts.append(cnt)
    return cats, np.array(baseline_fracs), np.array(chi2_fracs), np.array(counts), warnings

def plot_grouped(cats, fr_b, fr_c, counts, out_png):
    x = np.arange(len(cats))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10,6))
    ax.bar(x - width/2, fr_b, width, label='2 highest pT', color='C0')
    ax.bar(x + width/2, fr_c, width, label='chi2', color='C1')
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=45, ha='right')
    ax.set_ylim(0,1.05)
    ax.set_ylabel('Fraction of correct pairings')
    ax.legend()
    # for xi, cnt in zip(x, counts):
    #     if cnt > 0:
    #         ax.text(xi, 0.02, str(cnt), ha='center', va='bottom', fontsize=9, color='k')
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print("Saved", out_png)

def print_summary(summary):
    print("Category summary (baseline_key, chi2_key) and extracted counts:")
    for cat, info in summary.items():
        bkey = info["baseline_key"] or "<missing>"
        ckey = info["chi2_key"] or "<missing>"
        bas = info["baseline"]
        chi = info["chi2"]
        print(f"{cat:8} | baseline: {bkey:60} -> correct={bas[0]}, total={bas[1]}, frac_flag={bas[2]}")
        print(f"{'':8} | chi2:     {ckey:60} -> correct={chi[0]}, total={chi[1]}, frac_flag={chi[2]}")

import json

def save_event_eff_json(cats, fr_baseline, output_json):
    """
    Save the baseline/event efficiency by jet multiplicity to a JSON file
    matching the structure of your eff.json.
    """
    data = {"event_eff_by_mult": {}}

    # convert lists to mapping: "2", "3", "4", "5+"
    for cat, frac in zip(cats, fr_baseline):
        # convert category names to eff.json keys
        if cat == "2jets":
            key = "2"
        elif cat == "3jets":
            key = "3"
        elif cat == "4jets":
            key = "4"
        elif cat == "5plus":
            key = "5+"
        elif cat == "all":
            # optional, skip or store separately
            key = "all"
        else:
            key = cat  # fallback

        data["event_eff_by_mult"][key] = float(frac)

    with open(output_json, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved histogram-derived efficiencies to {output_json}")

def main():
    if len(sys.argv) < 3:
        print("Usage: plot_from_explicit_hist_names.py path/to/file.root out.png")
        return
    root_file = sys.argv[1]
    out_png = sys.argv[2]
    summary = read_all_counts(root_file, mapping)
    print_summary(summary)
    cats, fr_b, fr_c, counts, warnings = build_plot_data(summary)
    save_event_eff_json(cats, fr_b, "hist_event_eff.json")

    if warnings:
        print("Warnings:")
        for w in warnings:
            print(" -", w)
    plot_grouped(cats, fr_b, fr_c, counts, out_png)

if __name__ == "__main__":
    main()