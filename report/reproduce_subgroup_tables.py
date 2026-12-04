"""Recalculate the three main outcomes from the delivered v2 person-month table."""
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
data = pd.read_parquet(here.parent / "check/data/analysis_table_v2.parquet")
exposure = "exposure_group_human_beta"
rows = []
for split in ["age_group", "education_group"]:
    for (category, group), subset in data.groupby([split, exposure], observed=True):
        base = data.loc[data[exposure].eq(group), "WTFINL"].sum()
        share = 100 * subset.WTFINL.sum() / base
        for outcome, flag in [("multiple_jobholding", "mj_valid"), ("part_time", "hours_valid"), ("involuntary_pt_official", "wkstat_valid")]:
            valid = subset.loc[subset[flag].eq(True) & subset[outcome].notna()]
            rate = 100 * (valid.WTFINL * valid[outcome]).sum() / valid.WTFINL.sum()
            rows.append((split, category, group, outcome, len(valid), share, rate))
pd.DataFrame(rows, columns=["module", "category", "exposure", "outcome", "valid_n",
                            "within_exposure_share_pct", "weighted_rate_pct"]).to_csv(
    here / "subgroup_results.csv", index=False)
