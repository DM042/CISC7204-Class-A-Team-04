# =====================================================================
# Overall_Analysis - Team 04, CISC7204 Class A
# HE Xinhua · 
# Plain-Python entry point, identical to the code cells of
# Overall_Analysis.ipynb. Run from this folder:
#     python run_overall_analysis.py
# =====================================================================

# ---------------------------------------------------------------- cell 1
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

try:
    display
except NameError:
    display = print

HERE = Path.cwd()
DATA = HERE / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

TABLE = HERE.parent / "check" / "data" / "analysis_table_v2.parquet"

GROUPS = ["Low", "Mid", "High"]
GROUP_COL = "exposure_group_human_beta"
SCORES = [
    (GROUP_COL, "exposure_human_beta", "human_beta"),
    ("exposure_group_dv_beta", "exposure_dv_beta", "dv_beta"),
    ("exposure_group_human_gamma", "exposure_human_gamma", "human_gamma"),
]

NAVY, BLUE, RED, GREY = "#1F3864", "#005F95", "#C00000", "#595959"

print("python", sys.version.split()[0])
print("pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)
print("module folder", HERE)

# ---------------------------------------------------------------- cell 3
df = pd.read_parquet(TABLE)
n_rows = len(df)
weighted_total = float(df["WTFINL"].sum())
months = df.groupby(["YEAR", "MONTH"]).size()

checks = []
checks.append(("Base has 2,466,226 observations", n_rows == 2466226))
checks.append(("Weighted total is 8,624,657,804 person-months", round(weighted_total) == 8624657804))
checks.append(("56 available months", len(months) == 56))
checks.append(("All records are employed and at work (EMPSTAT 10)", bool((df["EMPSTAT"] == 10).all())))
checks.append(("All records are aged 18 or above", bool((df["AGE"] >= 18).all())))
checks.append(("OCC2010 inside 10-9750", bool(df["OCC2010"].between(10, 9750).all())))
checks.append(("Weights are positive and finite", bool(np.isfinite(df["WTFINL"]).all() and (df["WTFINL"] > 0).all())))

print("rows              ", n_rows)
print("columns           ", df.shape[1])
print("weighted person-mo", f"{weighted_total:,.1f}")
print("months            ", len(months))
print("first / last month", months.index[0], months.index[-1])
print()
for name, ok in checks:
    print(("PASS  " if ok else "FAIL  ") + name)

# ---------------------------------------------------------------- cell 5
mj = df["MULTJOB"] == 2
mj_valid = df["MULTJOB"].isin([1, 2])
pt = df["UHRSWORKT"].between(1, 34)
hours_valid = df["UHRSWORKT"].between(1, 996)
ipt = df["WKSTAT"].isin([21, 22])
proxy = df["AHRSWORKT"].between(1, 34) & df["WHYPTLWK"].isin([10, 20, 60])

agree = {
    "multiple_jobholding": int((mj == df["multiple_jobholding"].fillna(False).astype(bool)).sum()),
    "part_time": int((pt == df["part_time"].astype(bool)).sum()),
    "involuntary_pt_official": int((ipt == df["involuntary_pt_official"].fillna(False).astype(bool)).sum()),
}
checks.append(("MULTJOB flag reproduces stored column", agree["multiple_jobholding"] == n_rows))
checks.append(("Usual part-time flag reproduces stored column", agree["part_time"] == n_rows))
checks.append(("WKSTAT 21/22 flag reproduces stored column", agree["involuntary_pt_official"] == n_rows))
checks.append(("Valid usual hours are 1 to 996", int(hours_valid.sum()) == 2315165))
checks.append(("Part-time event is 1 to 34 usual hours", int((pt & ~hours_valid).sum()) == 0))
checks.append(("Reason-code proxy reproduces the stored column",
               int((proxy == df["involuntary_pt_proxy"].fillna(False).astype(bool)).sum()) == n_rows))
checks.append(("WKSTAT is valid for every record", bool(df["wkstat_valid"].all())))

definition = pd.DataFrame([
    ("Multiple jobholding", "MULTJOB = 2", "MULTJOB in {1,2}", int(mj_valid.sum()), int(mj.sum())),
    ("Usual part-time", "UHRSWORKT 1-34", "UHRSWORKT 1-996", int(hours_valid.sum()), int(pt.sum())),
    ("Involuntary part-time (WKSTAT 21/22)", "WKSTAT 21 or 22", "valid WKSTAT", int(df["WKSTAT"].notna().sum()), int(ipt.sum())),
], columns=["outcome", "positive_event", "valid_denominator", "valid_rows", "events"])
display(definition)

print()
print("official involuntary part-time cases:", int(ipt.sum()), "=", f"{100 * ipt.sum() / n_rows:.2f}% of unweighted base")
print("reason-code proxy cases            :", int(proxy.sum()))
print("official cases also flagged by proxy:", f"{100 * (ipt & proxy).sum() / ipt.sum():.1f}%")

# ---------------------------------------------------------------- cell 7
def weighted_terciles(values: pd.Series, weights: pd.Series):
    d = pd.DataFrame({"v": values, "w": weights}).dropna().sort_values("v")
    cum = np.cumsum(d["w"].to_numpy())
    total = cum[-1]
    q1 = float(d["v"].to_numpy()[np.searchsorted(cum, total / 3.0)])
    q2 = float(d["v"].to_numpy()[np.searchsorted(cum, 2.0 * total / 3.0)])
    return q1, q2

q1, q2 = weighted_terciles(df["exposure_human_beta"], df["WTFINL"])
regrouped = pd.cut(df["exposure_human_beta"], bins=[-np.inf, q1, q2, np.inf],
                   labels=GROUPS, include_lowest=True)
mismatch = int((regrouped.astype(str) != df[GROUP_COL].astype(str)).sum())

shares = (df.groupby(GROUP_COL, observed=True)["WTFINL"].sum() / weighted_total * 100).round(2)
matched = df.loc[df["exposure_human_beta"].notna(), "WTFINL"].sum() / weighted_total

print(f"cut-offs: {q1:.6f} and {q2:.6f}")
print("weighted shares (%):", shares.to_dict())
print(f"weighted coverage of the exposure match: {100 * matched:.2f}%")
print("records regrouped differently from the stored grouping:", mismatch)

checks.append(("Fixed cut-offs are 0.2333 and 0.4318", abs(q1 - 0.2333) < 5e-4 and abs(q2 - 0.4318) < 5e-4))
checks.append(("Stored grouping matches the recomputed terciles", mismatch == 0))
checks.append(("Weighted coverage is 100%", abs(matched - 1.0) < 1e-9))

# ---------------------------------------------------------------- cell 9
INDICATORS = [
    ("multiple_jobholding", mj, mj_valid, "Multiple jobholding", "final"),
    ("part_time", pt, hours_valid, "Usual part-time", "final"),
    ("involuntary_pt_official", ipt, None, "Involuntary part-time (WKSTAT 21/22)", "official_pending_signoff"),
    ("involuntary_pt_proxy", df["involuntary_pt_proxy"].fillna(False).astype(bool), None, "Involuntary part-time (reason-code proxy)", "comparison"),
    ("involuntary_pt_proxy_core_legacy", df["involuntary_pt_proxy_core_legacy"].fillna(False).astype(bool), None, "Involuntary part-time (proxy, narrow)", "comparison"),
    ("involuntary_pt_proxy_broad_legacy", df["involuntary_pt_proxy_broad_legacy"].fillna(False).astype(bool), None, "Involuntary part-time (proxy, broad)", "comparison"),
]


def summarize(event: pd.Series, denominator, group_col: str):
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        valid = sub if denominator is None else sub[denominator.loc[sub.index]]
        den = float(valid["WTFINL"].sum())
        events = float(valid.loc[event.loc[valid.index], "WTFINL"].sum())
        rows.append({"group": str(g), "rate_pct": 100.0 * events / den,
                     "n": int(len(valid)), "events": int(event.loc[valid.index].sum()),
                     "weighted_denominator": den})
    return pd.DataFrame(rows).set_index("group").reindex(GROUPS)


rows = []
for key, event, denominator, label, status in INDICATORS:
    t = summarize(event, denominator, GROUP_COL)
    row = {"indicator": key, "label": label, "status": status}
    for g in GROUPS:
        s = t.loc[g]
        row[f"{g.lower()}_rate_pct"] = float(s["rate_pct"])
        row[f"{g.lower()}_n"] = int(s["n"])
        row[f"{g.lower()}_events"] = int(s["events"])
        row[f"{g.lower()}_weighted_denominator"] = float(s["weighted_denominator"])
    row["high_minus_low_pp"] = row["high_rate_pct"] - row["low_rate_pct"]
    covered = df.loc[df["exposure_human_beta"].notna(), "WTFINL"].sum() / df["WTFINL"].sum()
    for g in GROUPS:
        sub = df[df[GROUP_COL] == g]
        row[f"{g.lower()}_weighted_coverage"] = round(float(
            sub.loc[sub["exposure_human_beta"].notna(), "WTFINL"].sum() / sub["WTFINL"].sum()), 6)
    rows.append(row)

ref = pd.DataFrame(rows)
ref.to_csv(DATA / "overall_reference.csv", index=False)

main = ref[ref["indicator"].isin(["multiple_jobholding", "part_time", "involuntary_pt_official"])].copy()
table = pd.DataFrame({
    "indicator": main["label"],
    "status": main["status"],
    "low_rate_pct": main["low_rate_pct"].round(4),
    "mid_rate_pct": main["mid_rate_pct"].round(4),
    "high_rate_pct": main["high_rate_pct"].round(4),
    "high_minus_low_pp": main["high_minus_low_pp"].round(4),
    "low_n": main["low_n"], "mid_n": main["mid_n"], "high_n": main["high_n"],
    "low_events": main["low_events"], "mid_events": main["mid_events"], "high_events": main["high_events"],
})
table.to_csv(OUT / "Overall_Table_v2.csv", index=False)

display(table[["indicator", "low_rate_pct", "mid_rate_pct", "high_rate_pct", "high_minus_low_pp"]])

expected = {
    "multiple_jobholding": (4.257403, 6.321266, 5.627578, 1.370175),
    "part_time": (18.580334, 14.815100, 12.568193, -6.012141),
    "involuntary_pt_official": (4.726971, 1.948040, 1.775331, -2.951640),
}
worst = 0.0
for key, (lo, mi, hi, gap) in expected.items():
    r = ref[ref["indicator"] == key].iloc[0]
    worst = max(worst, abs(r.low_rate_pct - lo), abs(r.mid_rate_pct - mi),
                abs(r.high_rate_pct - hi), abs(r.high_minus_low_pp - gap))
print(f"max |difference| against the team reference: {worst:.6f}")
checks.append(("Rates reproduce the team reference", worst < 1e-5))

# ---------------------------------------------------------------- cell 11
rows = []
for group_col, score_col, label in SCORES:
    for key, event, denominator, name, _ in INDICATORS[:3]:
        t = summarize(event, denominator, group_col)
        for g in GROUPS:
            s = t.loc[g]
            rows.append({"score": label, "outcome": key, "exposure_group": g,
                         "weighted_rate_pct": float(s["rate_pct"]), "n": int(s["n"]),
                         "events": int(s["events"]), "weighted_denominator": float(s["weighted_denominator"])})
rob = pd.DataFrame(rows)
rob.to_csv(OUT / "Robustness_Scores_v2.csv", index=False)

gaps = (rob.pivot_table(index=["score", "outcome"], columns="exposure_group", values="weighted_rate_pct")
          .assign(high_minus_low=lambda d: d["High"] - d["Low"]))
display(gaps.round(2))
print("signs preserved for every score:", bool((gaps["high_minus_low"] < 0).sum() == 6))

# ---------------------------------------------------------------- cell 13
plt.rcParams["font.family"] = "DejaVu Sans"

FIG1_CAPTION = (
    "IPUMS CPS Basic Monthly, Jan 2022 - Sep 2026 (56 months; October 2025 not collected). Employed adults 18+, WTFINL weights,\n"
    "exposure_group_human_beta (weighted terciles of the Eloundou human rating). Unweighted n per exposure group = 815,663 / 831,412 / 819,151;\n"
    "usual part-time denominators = 756,662 / 778,354 / 780,149. Estimates are descriptive shares, not causal effects."
)


def plot_rates(path: Path) -> None:
    panels = [("multiple_jobholding", "Multiple jobholding"),
              ("part_time", "Usual part-time"),
              ("involuntary_pt_official", "Involuntary part-time\n(WKSTAT 21/22)")]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), dpi=300)
    for ax, (key, title) in zip(axes, panels):
        r = ref[ref["indicator"] == key].iloc[0]
        ys = [r.low_rate_pct, r.mid_rate_pct, r.high_rate_pct]
        ns = [r.low_n, r.mid_n, r.high_n]
        ax.plot([0, 1, 2], ys, "-o", color=NAVY, linewidth=1.4, markersize=7,
                markerfacecolor="white", markeredgewidth=1.6, zorder=3)
        for xi, y in zip([0, 1, 2], ys):
            ax.annotate(f"{y:.2f}", (xi, y), textcoords="offset points", xytext=(0, 11),
                        ha="center", fontsize=9, color=NAVY)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{g}\nn={n/1000:,.0f}k" for g, n in zip(GROUPS, ns)], fontsize=8.5)
        ax.set_title(title, fontsize=10, color=NAVY, pad=10, linespacing=1.25)
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#BFBFBF")
        ax.tick_params(colors=GREY, labelsize=8.5)
        ax.set_ylim(0, max(ys) * 1.42)
        ax.set_xlim(-0.45, 2.45)
        gap = r.high_minus_low_pp
        ax.set_xlabel(f"High - Low = {gap:+.2f} pp".replace("-", "\u2212"), fontsize=9,
                      color=RED if gap < 0 else BLUE, labelpad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.text(0.012, 0.985, "Weighted rates by occupational AI-exposure group", fontsize=13,
             color=NAVY, ha="left", va="top")
    fig.text(0.012, 0.018, FIG1_CAPTION, fontsize=6.6, color=GREY, ha="left", va="bottom", linespacing=1.5)
    fig.tight_layout(rect=[0, 0.105, 1, 0.925])
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", path)


plot_rates(OUT / "rates_by_exposure_group.png")

try:
    from IPython.display import Image, display as _show
    _show(Image(filename=str(OUT / "rates_by_exposure_group.png")))
except Exception:
    pass


# ---------------------------------------------------------------- cell 14
def plot_gaps(path: Path) -> None:
    order = [("multiple_jobholding", "Multiple jobholding"),
             ("part_time", "Usual part-time"),
             ("involuntary_pt_official", "Involuntary part-time\n(WKSTAT 21/22)")][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=300)
    for y, (key, _) in zip(range(len(order)), order):
        gap = float(ref.loc[ref["indicator"] == key, "high_minus_low_pp"].iloc[0])
        colour = RED if gap < 0 else BLUE
        ax.plot([gap], [y], "o", color=colour, markersize=8.5, zorder=3)
        ax.annotate(f"{gap:+.2f} pp".replace("-", "\u2212"), (gap, y), textcoords="offset points",
                    xytext=(0, 13), ha="center", fontsize=9, color=colour)
    ax.axvline(0, color="#404040", linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([t for _, t in order], fontsize=9, color="#333333", linespacing=1.3)
    ax.set_ylim(-0.6, len(order) - 0.25)
    ax.set_xlim(-11.5, 2.0)
    ax.set_xlabel("High-exposure minus low-exposure group (percentage points)", fontsize=9, color=GREY)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#BFBFBF")
    ax.tick_params(colors=GREY, labelsize=8.5)
    fig.text(0.012, 0.985, "High-minus-low gaps, overall", fontsize=13, color=NAVY, ha="left", va="top")
    fig.text(0.012, 0.02,
             "Same sample and weights as Figure 1. With roughly 810,000 unweighted observations per group, "
             "approximate 95% intervals are narrower\nthan the markers; they are not design-based (the extract "
             "carries no STRATA/PSU variables).",
             fontsize=6.6, color=GREY, ha="left", va="bottom", linespacing=1.5)
    fig.tight_layout(rect=[0, 0.13, 1, 0.9])
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", path)


plot_gaps(OUT / "gaps.png")

try:
    from IPython.display import Image, display as _show
    _show(Image(filename=str(OUT / "gaps.png")))
except Exception:
    pass


# ---------------------------------------------------------------- cell 16
va = pd.DataFrame(checks, columns=["check", "passed"])
va.to_csv(OUT / "validation_checks.csv", index=False)

summary = {
    "python": sys.version,
    "platform": sys.platform,
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "input_rows": int(n_rows),
    "weighted_person_months": round(weighted_total, 4),
    "valid_hours_rows": int(hours_valid.sum()),
    "official_involuntary_events": int(ipt.sum()),
    "tercile_cutoffs": [round(q1, 6), round(q2, 6)],
    "checks_passed": int(va["passed"].sum()),
    "checks_total": int(len(va)),
}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(va.to_string(index=False))
print()
print("checks passed:", summary["checks_passed"], "/", summary["checks_total"])
print(json.dumps({k: summary[k] for k in ("input_rows", "valid_hours_rows", "official_involuntary_events", "tercile_cutoffs")}, indent=2))
assert bool(va["passed"].all()), "one or more validation checks failed — do not ship this module"
print("\noutputs written:", sorted(p.name for p in OUT.iterdir()))
