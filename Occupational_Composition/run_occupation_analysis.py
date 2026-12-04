from pathlib import Path
import os
import sys
import json
import shutil
import subprocess
import platform
import numpy as np
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd()
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
df = pd.read_parquet(ROOT / "../check/data/analysis_table_v2.parquet")
reference = pd.read_csv(ROOT / "../check/data/summary_rates_v2_wide.csv")
GROUPS = ["Low", "Mid", "High"]
checks = []

def check(name, condition):
    passed = bool(condition)
    checks.append({"check": name, "passed": passed})
    assert passed, name

print(f"Input records: {len(df):,}")
print(f"Columns: {len(df.columns)}")
display(df.dtypes.astype(str).rename("dtype").to_frame())


check("Base has 2,466,226 observations", len(df) == 2466226)
check("Adults at work", df.AGE.ge(18).all() and df.EMPSTAT.eq(10).all())
check("Finite positive weights", np.isfinite(df.WTFINL).all() and df.WTFINL.gt(0).all())
check("Human Beta groups complete", df.exposure_group_human_beta.notna().all())
check("56 available months", df[["YEAR", "MONTH"]].drop_duplicates().shape[0] == 56)
check("Valid usual hours are 1 to 996", df.hours_valid.eq(df.UHRSWORKT.between(1, 996)).all())
check("Part-time event is 1 to 34 usual hours", df.part_time.eq(df.UHRSWORKT.between(1, 34)).all())
valid = df.loc[df.hours_valid].copy()
check("Usual-hours sample has 2,315,165 observations", len(valid) == 2315165)
print(f"Valid usual-hours records: {len(valid):,}")
display(valid.groupby("exposure_group_human_beta", observed=True).agg(
    records=("WTFINL", "size"), weighted_denominator=("WTFINL", "sum")
).reindex(GROUPS))


codes = valid.OCC2010
valid["family"] = np.select(
    [codes.lt(1000), codes.between(1000, 1999), codes.between(3600, 4699),
     codes.between(5000, 5999), codes.ge(6000)],
    ["Management and business", "STEM", "Service", "Office support",
     "Manual production and transport"], default="Other",
)
valid["pt_weight"] = valid.WTFINL.where(valid.part_time, 0)
rows = []
reconciliation = []
target = reference.loc[reference.indicator.eq("part_time")].iloc[0]
for group in GROUPS:
    subset = valid.loc[valid.exposure_group_human_beta.eq(group)]
    prefix = {"Low": "low", "Mid": "mid", "High": "high"}[group]
    denominator = subset.WTFINL.sum()
    numerator = subset.pt_weight.sum()
    rate = 100 * numerator / denominator
    check(f"{group}: valid count", len(subset) == target[prefix + "_n"])
    check(f"{group}: event count", int(subset.part_time.sum()) == target[prefix + "_events"])
    check(f"{group}: weighted denominator",
          np.isclose(denominator, target[prefix + "_weighted_denominator"], rtol=1e-12))
    check(f"{group}: weighted rate",
          np.isclose(rate, target[prefix + "_rate_pct"], rtol=1e-12))
    reconciliation.append({"exposure": group, "records": len(subset),
                           "weighted_denominator": denominator, "part_time_pct": rate})
    for family, family_data in subset.groupby("family", observed=True):
        weight = family_data.WTFINL.sum()
        pt_weight = family_data.pt_weight.sum()
        rows.append({
            "exposure": group, "family": family, "n": len(family_data),
            "weighted_denominator": weight, "weighted_part_time": pt_weight,
            "share_pct": 100 * weight / denominator,
            "within_rate_pct": 100 * pt_weight / weight,
            "contribution_pp": 100 * pt_weight / denominator,
            "part_timer_share_pct": 100 * pt_weight / numerator,
        })
composition = pd.DataFrame(rows)
reconciliation = pd.DataFrame(reconciliation)
composition.to_csv(OUT / "occupation_composition.csv", index=False)
reconciliation.to_csv(OUT / "overall_reconciliation.csv", index=False)
display(composition.round(4))
display(reconciliation.round(6))


summary = []
for group in GROUPS:
    subset = composition.loc[composition.exposure.eq(group)]
    overall = reconciliation.loc[reconciliation.exposure.eq(group), "part_time_pct"].iloc[0]
    check(f"{group}: shares sum to 100", np.isclose(subset.share_pct.sum(), 100, atol=1e-10))
    check(f"{group}: contributions sum to rate",
          np.isclose(subset.contribution_pp.sum(), overall, atol=1e-10))
    service = subset.loc[subset.family.eq("Service")]
    summary.append({
        "exposure": group, "overall_part_time_pct": overall,
        "service_employment_share_pct": service.share_pct.sum(),
        "service_within_rate_pct": None if service.empty else service.within_rate_pct.iloc[0],
        "service_contribution_pp": service.contribution_pp.sum(),
        "service_share_of_part_time_pct": service.part_timer_share_pct.sum(),
    })
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "service_summary.csv", index=False)
pd.DataFrame(checks).to_csv(OUT / "validation_checks.csv", index=False)
print(f"{len(checks)} checks passed.")
display(summary.round(4))
print("High-minus-Low gap:",
      reconciliation.set_index("exposure").loc["High", "part_time_pct"]
      - reconciliation.set_index("exposure").loc["Low", "part_time_pct"])


rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
if not rscript and Path("D:/R-4.4.1/bin/Rscript.exe").is_file():
    rscript = "D:/R-4.4.1/bin/Rscript.exe"
if not rscript:
    raise FileNotFoundError("Install R and put Rscript on PATH, or set RSCRIPT to its full path.")
result = subprocess.run([rscript, "figures.R"], cwd=ROOT, capture_output=True, text=True)
(OUT / "r_render.log").write_text(result.stdout + result.stderr, encoding="utf-8")
if result.returncode != 0:
    raise RuntimeError("R failed. See outputs/r_render.log.")
for filename in ["composition.png", "rates.png", "contribution.png"]:
    display(Image(filename=str(OUT / filename), width=850))


environment = {
    "python": sys.version, "platform": platform.platform(),
    "pandas": pd.__version__, "numpy": np.__version__,
    "checks_passed": len(checks), "input_rows": len(df), "valid_hours_rows": len(valid),
}
(OUT / "run_summary.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(json.dumps(environment, indent=2))
