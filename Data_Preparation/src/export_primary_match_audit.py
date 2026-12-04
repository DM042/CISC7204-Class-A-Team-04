"""Export a trace of the Human Beta matches and reconcile it to the released mapping."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from build_analysis_table_v2 import ROOT, build_occ2soc10, load_exposure, load_soc2soc18


def main():
    bridges = build_occ2soc10().merge(
        load_soc2soc18(), left_on="SOC2010", right_on="soc2010", how="left"
    ).merge(load_exposure(), left_on="soc2018", right_on="SOC18", how="left")
    score = "exposure_human_beta"
    by_soc = bridges.groupby("SOC2010")[score].mean()
    released = pd.read_csv(
        ROOT.parent / "Member3_Age_Analysis_Submission/data/reference/exposure_mapping_v2.csv"
    ).set_index("OCC2010")
    trace = []
    for occ, group in bridges.groupby("OCC2010", sort=True):
        exact = group.dropna(subset=[score])
        if not exact.empty:
            method = "exact"
            scores = exact[score].unique()
            for soc, dest, value in exact[["SOC2010", "soc2018", score]].drop_duplicates().itertuples(index=False, name=None):
                trace.append((occ, method, soc, "", soc, dest, value))
        else:
            scores = []
            for soc in group.SOC2010.dropna().unique():
                digits = re.sub(r"\D", "", soc)
                for length in range(len(digits), 1, -1):
                    prefix = digits[:length]
                    candidates = by_soc[by_soc.index.str.startswith(prefix)].dropna()
                    if not candidates.empty:
                        for matched, value in candidates.items():
                            scores.append(value)
                            trace.append((occ, "prefix", soc, prefix, matched, "", value))
                        break
            method = "prefix" if scores else "none"
            if not scores:
                trace.append((occ, method, "", "", "", "", np.nan))
        expected = released.loc[occ]
        value = np.mean(scores) if len(scores) else np.nan
        assert method == expected.mapping_type and np.isclose(
            value, expected[score], atol=1e-12, rtol=0, equal_nan=True
        ), occ
    assert len(released) == bridges.OCC2010.nunique()
    frame = pd.DataFrame(trace, columns=[
        "OCC2010", "method", "source_SOC2010", "accepted_prefix", "matched_SOC2010",
        "exact_SOC2018", "component_human_beta"
    ])
    frame.to_csv(ROOT / "outputs/primary_match_audit.csv", index=False)
    print(f"Reconciled {len(released)} occupational codes with the release.")


if __name__ == "__main__":
    main()
