from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
# Generated from the executable code cells of the age-analysis notebook.
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Image, Markdown

candidates = [Path.cwd(), *Path.cwd().parents]
ROOT = next((p for p in candidates if (p / "data" / "age_input_v2.parquet").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("Unzip the full package and run this notebook from its folder; data/age_input_v2.parquet is required.")
DATA = ROOT / "data"
REF = DATA / "reference"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
manifest = json.loads((DATA / "input_manifest.json").read_text())
input_path = DATA / "age_input_v2.parquet"
input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
assert input_hash == manifest["input_sha256"], "Input bytes differ from the supplied v2 snapshot."
df = pd.read_parquet(input_path)
AGES = ["18-34", "35-54", "55+"]
GROUPS = ["Low", "Mid", "High"]
GROUP = "exposure_group_human_beta"
AGE = "age_group"
WEIGHT = "WTFINL"
assert len(df) == manifest["rows"] == 2466226
versions = {"Python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "matplotlib": matplotlib.__version__}
display(pd.DataFrame(versions.items(), columns=["Component", "Version"]))
print(f"Input: {len(df):,} person-months. SHA-256 verified.")

checks = []
def check(name, condition):
    passed = bool(condition)
    checks.append({"Check": name, "Passed": passed})
    assert passed, name

check("All observations are at-work adults", (df.EMPSTAT.eq(10) & df.AGE.ge(18)).all())
check("Valid occupation code range", df.OCC2010.between(10, 9750).all())
check("Positive finite weights", (df.WTFINL.gt(0) & np.isfinite(df.WTFINL)).all())
check("Primary scores are finite", np.isfinite(df.exposure_human_beta).all())

cutpoints = pd.read_csv(REF / "exposure_group_cutpoints_v2.csv")
cut = cutpoints.loc[cutpoints.score.eq("human_beta")].iloc[0]
q33, q67 = float(cut.q33), float(cut.q67)
expected_groups = pd.cut(df.exposure_human_beta, [-np.inf, q33, q67, np.inf], labels=GROUPS)
check("Stored groups match fixed pooled Human Beta cutoffs", np.array_equal(expected_groups.astype(str), df[GROUP].astype(str)))
expected_ages = pd.cut(df.AGE, [17, 34, 54, np.inf], labels=AGES)
check("Stored age categories match age boundaries", np.array_equal(expected_ages.astype(str), df[AGE].astype(str)))

mapping = pd.read_csv(REF / "exposure_mapping_v2.csv")
check("Occupation-score mapping has unique keys", mapping.OCC2010.is_unique)
mapped_scores = df.OCC2010.map(mapping.set_index("OCC2010").exposure_human_beta)
check("Every row matches the supplied Human Beta occupation map", np.allclose(mapped_scores, df.exposure_human_beta, rtol=0, atol=1e-12))

period = pd.to_datetime(dict(year=df.YEAR, month=df.MONTH, day=1))
observed_months = pd.DatetimeIndex(period.unique()).sort_values()
expected_months = pd.date_range("2022-01-01", "2026-09-01", freq="MS").difference(pd.DatetimeIndex(["2025-10-01"]))
check("Expected 56 available months", observed_months.equals(expected_months))
print(f"Common cutoffs: q33={q33:.16f}, q67={q67:.16f}")
print(f"Available months: {len(observed_months)}; October 2025 absent; 2026 is partial.")
display(pd.DataFrame(checks))

monthly = df.groupby(["YEAR", "MONTH"], observed=True).agg(n=(WEIGHT, "size"), weighted_person_months=(WEIGHT, "sum")).reset_index()
age_eda = df.groupby(AGE, observed=True).agg(n=(WEIGHT, "size"), weighted_person_months=(WEIGHT, "sum"), age_min=("AGE", "min"), age_max=("AGE", "max")).reindex(AGES)
group_eda = df.groupby(GROUP, observed=True).agg(n=(WEIGHT, "size"), weighted_person_months=(WEIGHT, "sum"), score_min=("exposure_human_beta", "min"), score_max=("exposure_human_beta", "max")).reindex(GROUPS)
group_eda["weighted_share_pct"] = group_eda.weighted_person_months / df.WTFINL.sum() * 100
display(age_eda.round(4))
display(group_eda.round(6))
monthly.to_csv(OUT / "monthly_coverage.csv", index=False)
age_eda.to_csv(OUT / "age_sample_profile.csv")
group_eda.to_csv(OUT / "exposure_group_profile.csv")

SPECS = {
    "multiple_jobholding": {"label": "Multiple jobholding", "valid": df.MULTJOB.isin([1, 2]), "event": df.MULTJOB.eq(2), "stored_valid": "mj_valid", "stored_event": "multiple_jobholding"},
    "part_time": {"label": "Usual part-time", "valid": df.UHRSWORKT.between(1, 996), "event": df.UHRSWORKT.between(1, 34), "stored_valid": "hours_valid", "stored_event": "part_time"},
    "involuntary_pt_official": {"label": "Involuntary part-time (WKSTAT 21/22)", "valid": df.WKSTAT.isin([11, 12, 13, 14, 15, 21, 22, 41, 42]), "event": df.WKSTAT.isin([21, 22]), "stored_valid": "wkstat_valid", "stored_event": "involuntary_pt_official"},
}
coverage = []
for outcome, spec in SPECS.items():
    spec["event"] = spec["event"] & spec["valid"]
    check(outcome + ": valid flag agrees with supplied data", np.array_equal(spec["valid"], df[spec["stored_valid"]]))
    check(outcome + ": event flag agrees with supplied data", np.array_equal(spec["event"], df[spec["stored_event"]]))
    coverage.append({"outcome": outcome, "base_n": len(df), "valid_n": int(spec["valid"].sum()), "excluded_n": int((~spec["valid"]).sum()), "valid_weighted_share_pct": df.loc[spec["valid"], WEIGHT].sum() / df.WTFINL.sum() * 100})
econ_event = SPECS["involuntary_pt_official"]["event"]
check("WKSTAT events have short actual hours", df.loc[econ_event, "AHRSWORKT"].between(1, 34).all())
coverage = pd.DataFrame(coverage)
display(coverage.round(4))
coverage.to_csv(OUT / "outcome_validity_coverage.csv", index=False)

index = pd.MultiIndex.from_product([AGES, GROUPS], names=[AGE, GROUP])
base = df.groupby([AGE, GROUP], observed=True).agg(base_n=(WEIGHT, "size"), weighted_base=(WEIGHT, "sum")).reindex(index)
composition = base.reset_index()
composition["age_share_pct"] = composition.weighted_base / composition.groupby(GROUP, observed=True).weighted_base.transform("sum") * 100
check("Age shares sum to 100 within each exposure group", np.allclose(composition.groupby(GROUP, observed=True).age_share_pct.sum(), 100))

rows = []
for outcome, spec in SPECS.items():
    valid_data = df.loc[spec["valid"], [AGE, GROUP, WEIGHT]].copy()
    valid_data["event"] = spec["event"].loc[spec["valid"]].astype(int)
    valid_data["weighted_event"] = valid_data[WEIGHT] * valid_data.event
    stats = valid_data.groupby([AGE, GROUP], observed=True).agg(n=(WEIGHT, "size"), events=("event", "sum"), weighted_denominator=(WEIGHT, "sum"), weighted_numerator=("weighted_event", "sum")).reindex(index)
    stats = stats.join(base)
    stats["excluded_n"] = stats.base_n - stats.n
    stats["valid_weighted_share_pct"] = stats.weighted_denominator / stats.weighted_base * 100
    stats["weighted_rate"] = stats.weighted_numerator / stats.weighted_denominator
    stats["weighted_rate_pct"] = stats.weighted_rate * 100
    stats["outcome"] = outcome
    rows.append(stats.reset_index())
rates = pd.concat(rows, ignore_index=True)
check("All 27 age x exposure x outcome cells exist", len(rates) == 27 and rates.n.gt(0).all())
check("All calculated rates are between 0 and 100", rates.weighted_rate_pct.between(0, 100).all())
display(composition.round(4))
display(rates[[AGE, GROUP, "outcome", "n", "events", "excluded_n", "weighted_rate_pct"]].round(4))
composition.to_csv(OUT / "age_composition.csv", index=False)
rates.to_csv(OUT / "age_outcome_rates.csv", index=False)

keys = [AGE, GROUP, "outcome"]
reference = pd.read_csv(REF / "summary_by_age_v2.csv")
reference = reference.loc[reference.outcome.isin(SPECS)]
comparison = rates.merge(reference[keys + ["weighted_rate", "n", "events", "weighted_denominator"]], on=keys, suffixes=("_calculated", "_reference"), validate="one_to_one")
check("All 27 reference rows reconciled", len(comparison) == 27)
check("Age rates reproduce team reference", np.allclose(comparison.weighted_rate_calculated, comparison.weighted_rate_reference, rtol=0, atol=1e-12))
check("Age valid counts and event counts reproduce reference", (comparison.n_calculated.eq(comparison.n_reference) & comparison.events_calculated.eq(comparison.events_reference)).all())
check("Age weighted denominators reproduce reference", np.allclose(comparison.weighted_denominator_calculated, comparison.weighted_denominator_reference, rtol=1e-12, atol=1e-4))

team_overall = pd.read_csv(ROOT.parent / "check" / "data" / "summary_rates_v2_wide.csv")
reconciliation = []
for outcome in SPECS:
    for group in GROUPS:
        part = rates.loc[rates.outcome.eq(outcome) & rates[GROUP].eq(group)]
        calculated = part.weighted_numerator.sum() / part.weighted_denominator.sum() * 100
        expected = float(team_overall.loc[team_overall.indicator.eq(outcome), group.lower() + "_rate_pct"].iloc[0])
        reconciliation.append({"outcome": outcome, "exposure": group, "calculated_rate_pct": calculated, "team_rate_pct": expected, "absolute_difference_pp": abs(calculated - expected)})
reconciliation = pd.DataFrame(reconciliation)
check("Age aggregates reproduce all nine overall rates", reconciliation.absolute_difference_pp.lt(1e-10).all())
wide_rates = rates.pivot(index=[AGE, "outcome"], columns=GROUP, values="weighted_rate_pct")
gaps = wide_rates.assign(high_minus_low_pp=wide_rates.High - wide_rates.Low).reset_index()
display(reconciliation.round(10))
display(gaps.round(4))
reconciliation.to_csv(OUT / "overall_reconciliation.csv", index=False)
gaps.to_csv(OUT / "age_high_minus_low.csv", index=False)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white", "axes.facecolor": "white", "svg.fonttype": "none"})
COLORS = {"Low": "#88AFBE", "Mid": "#00699E", "High": "#D9434C"}
AGE_COLORS = ["#AFCBD7", "#00699E", "#E74750"]
fig, ax = plt.subplots(figsize=(11.5, 4.6))
left = np.zeros(3)
for age, color in zip(AGES, AGE_COLORS):
    values = composition.loc[composition[AGE].eq(age)].set_index(GROUP).loc[GROUPS, "age_share_pct"].to_numpy()
    ax.barh(range(3), values, left=left, label=age, color=color, height=0.58)
    for j, value in enumerate(values):
        ax.text(left[j] + value/2, j, f"{value:.1f}%", ha="center", va="center", color="#16384D" if age == AGES[0] else "white", weight="bold")
    left += values
ax.set_yticks(range(3), ["Low", "Middle", "High"])
ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.set_xlabel("Weighted share within each exposure group")
ax.set_title("Age composition by occupational AI exposure", loc="left", pad=16)
ax.set_axisbelow(True); ax.grid(axis="x", color="#DDE5EA", linewidth=0.8)
ax.legend(title="Age group", loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
fig.text(0.01, 0.01, "Human Beta v2; age 18+, EMPSTAT=10; WTFINL; Jan 2022–Sep 2026, Oct 2025 absent.", fontsize=9, color="#4B6273")
fig.tight_layout(rect=(0, 0.09, 1, 1))
for ext in ["png", "svg"]: fig.savefig(OUT / f"figure1_age_composition.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(OUT / "figure1_age_composition.png")))
young_comp = composition.loc[composition[AGE].eq("18-34")].set_index(GROUP)
display(Markdown(f"**Finding:** the share aged 18–34 is **{young_comp.loc['Low', 'age_share_pct']:.1f}%** in Low exposure and **{young_comp.loc['High', 'age_share_pct']:.1f}%** in High exposure."))

fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.4), sharex=True)
markers = {"Low": "o", "Mid": "s", "High": "^"}
limits = {"multiple_jobholding": (8, 2), "part_time": (30, 10), "involuntary_pt_official": (8, 2)}
x = np.arange(3)
for ax, (outcome, spec) in zip(axes, SPECS.items()):
    for group in GROUPS:
        values = rates.loc[rates.outcome.eq(outcome) & rates[GROUP].eq(group)].set_index(AGE).loc[AGES, "weighted_rate_pct"].to_numpy()
        ax.plot(x, values, color=COLORS[group], marker=markers[group], markersize=6, linewidth=2, label="Middle" if group == "Mid" else group)
    maximum, step = limits[outcome]
    ax.set_ylim(0, maximum); ax.set_yticks(np.arange(0, maximum + step, step))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Weighted rate"); ax.set_title(spec["label"], loc="left", fontsize=12)
    ax.grid(axis="y", color="#DDE5EA", linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xticks(x, ["18–34", "35–54", "55+"]); ax.tick_params(labelbottom=True)
axes[0].legend(loc="upper right", ncol=3, frameon=False)
axes[-1].set_xlabel("Age group (ordered categories, not longitudinal trajectories)")
fig.suptitle("Employment indicators by age and occupational AI exposure", fontsize=16, weight="bold", y=0.995)
fig.text(0.01, 0.005, "Human Beta v2; EMPSTAT=10; WTFINL; outcome-specific valid denominators. No uncertainty intervals shown.", fontsize=9, color="#4B6273")
fig.tight_layout(rect=(0, 0.035, 1, 0.97), h_pad=1.7)
for ext in ["png", "svg"]: fig.savefig(OUT / f"figure2_age_indicators.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(OUT / "figure2_age_indicators.png")))
part = rates.loc[rates.outcome.eq("part_time") & rates[AGE].eq("18-34")].set_index(GROUP)
display(Markdown(f"**Finding:** ages 18–34 have usual part-time rates of **{part.loc['Low', 'weighted_rate_pct']:.2f}%** (Low) and **{part.loc['High', 'weighted_rate_pct']:.2f}%** (High). Middle exposure has the largest multiple-jobholding rate in each age group."))

fig, ax = plt.subplots(figsize=(11.5, 5.0))
y = np.arange(3); offsets = [-0.23, 0, 0.23]
outcome_colors = ["#00699E", "#D9434C", "#88AFBE"]
for (outcome, spec), offset, color in zip(SPECS.items(), offsets, outcome_colors):
    vals = gaps.loc[gaps.outcome.eq(outcome)].set_index(AGE).loc[AGES, "high_minus_low_pp"].to_numpy()
    ax.barh(y + offset, vals, height=0.21, color=color, label=spec["label"])
    for yy, v in zip(y + offset, vals):
        ax.text(v + (0.09 if v >= 0 else -0.09), yy, f"{v:+.2f}", ha="left" if v >= 0 else "right", va="center", fontsize=10)
ax.axvline(0, color="#28485D", linewidth=1)
ax.set_yticks(y, ["18–34", "35–54", "55+"]); ax.invert_yaxis()
ax.set_xlim(-9, 3); ax.set_xticks([-9, -6, -3, 0, 3])
ax.set_xlabel("High minus Low (percentage points)")
ax.set_title("Employment-indicator differences within age groups", loc="left", pad=16)
ax.set_axisbelow(True); ax.grid(axis="x", color="#DDE5EA", linewidth=0.8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
fig.text(0.01, 0.005, "Common Human Beta v2 groups; EMPSTAT=10; WTFINL; descriptive differences without uncertainty intervals.", fontsize=9, color="#4B6273")
fig.tight_layout(rect=(0, 0.12, 1, 1))
for ext in ["png", "svg"]: fig.savefig(OUT / f"figure3_age_gaps.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(OUT / "figure3_age_gaps.png")))
young_gap = float(gaps.loc[gaps[AGE].eq("18-34") & gaps.outcome.eq("part_time"), "high_minus_low_pp"].iloc[0])
display(Markdown(f"**Finding:** the usual part-time gap for ages 18–34 is **{young_gap:+.2f} percentage points**, the largest absolute usual part-time gap among the three age groups."))

check("Main figure files exist", all((OUT / f"figure{i}_{name}.png").is_file() for i, name in [(1, "age_composition"), (2, "age_indicators"), (3, "age_gaps")]))
check("Usual part-time High-Low gaps are negative at every age", gaps.loc[gaps.outcome.eq("part_time"), "high_minus_low_pp"].lt(0).all())
check("Economic-reason part-time High-Low gaps are negative at every age", gaps.loc[gaps.outcome.eq("involuntary_pt_official"), "high_minus_low_pp"].lt(0).all())
check("Multiple-jobholding High-Low gaps are positive at every age", gaps.loc[gaps.outcome.eq("multiple_jobholding"), "high_minus_low_pp"].gt(0).all())
for age in AGES:
    mj = rates.loc[rates.outcome.eq("multiple_jobholding") & rates[AGE].eq(age)].set_index(GROUP).weighted_rate_pct
    check(f"Middle has highest multiple-jobholding rate, age {age}", mj.idxmax() == "Mid")
audit = pd.DataFrame(checks)
display(audit)
audit.to_csv(OUT / "validation_checks.csv", index=False)
(OUT / "run_summary.json").write_text(json.dumps({"input_sha256": input_hash, "rows": len(df), "available_months": len(observed_months), "primary_score": "human_rating_beta", "q33": q33, "q67": q67, "checks_passed": int(audit.Passed.sum()), "checks_total": len(audit), "versions": versions}, indent=2))
print(f"Completed: {len(audit)} checks passed. Tables and three figures are in outputs/.")
