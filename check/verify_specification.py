"""Check Team 04's supplied analysis tables and write audit evidence."""
from pathlib import Path
import numpy as np
import pandas as pd


def verify(root):
    data = root / "data"
    out = root / "results"
    out.mkdir(exist_ok=True)
    v2 = pd.read_parquet(data / "analysis_table_v2.parquet")
    legacy = pd.read_parquet(data / "analysis_table.parquet")
    assert v2.EMPSTAT.eq(10).all() and v2.AGE.ge(18).all()
    assert np.isfinite(v2.WTFINL).all() and v2.WTFINL.gt(0).all()
    month_counts = v2.groupby(["YEAR", "MONTH"]).size().rename("person_months")
    month_counts.to_csv(out / "sample_by_month.csv")
    assert len(month_counts) == 56 and (2025, 10) not in month_counts.index

    aliases = {"exposure_human": "exposure_human_gamma",
               "exposure_beta": "exposure_dv_beta", "exposure_gamma": "exposure_dv_gamma"}
    for old, new in aliases.items():
        before = legacy.groupby("OCC2010")[old]
        after = v2.groupby("OCC2010")[new]
        assert before.nunique(dropna=False).eq(1).all() and after.nunique(dropna=False).eq(1).all()
        pd.testing.assert_series_equal(before.first(), after.first(), check_names=False)

    weights = v2.groupby("exposure_human_beta").WTFINL.sum().sort_index()
    assert v2.exposure_human_beta.notna().all()
    cumulative = weights.cumsum()
    cutoffs = weights.index[cumulative.searchsorted(weights.sum() * np.array([1/3, 2/3]))]
    q1, q2 = cutoffs
    labels = np.select([v2.exposure_human_beta <= q1, v2.exposure_human_beta <= q2],
                       ["Low", "Mid"], default="High")
    assert (labels == v2.exposure_group_human_beta).all()
    print("Fixed Human Beta cutoffs:", q1, q2)
    groups = v2.groupby("exposure_group_human_beta").WTFINL.sum()
    print("Weighted shares (%):", (100 * groups / groups.sum()).round(3).to_dict())

    mapping = pd.read_csv(data / "exposure_mapping(1).csv")
    used = v2.groupby("OCC2010").agg(person_months=("YEAR", "size"), weight=("WTFINL", "sum"))
    review = mapping.merge(used, on="OCC2010", how="outer", validate="one_to_one", indicator=True)
    assert not review["_merge"].eq("right_only").any()
    review["in_v2"] = review["_merge"].eq("both")
    review = review.rename(columns={"mapping_type": "legacy_mapping_type"})
    review.loc[review.legacy_mapping_type.eq("prefix")].drop(columns="_merge").to_csv(
        out / "legacy_prefix_review.csv", index=False)
    print("Legacy method labels on occupations present in v2:")
    print(review.loc[review.in_v2].groupby("legacy_mapping_type").agg(
        codes=("OCC2010", "size"), person_months=("person_months", "sum"), weight=("weight", "sum")))
    print("These labels do not identify the individual SOC and O*NET links in the final build.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
