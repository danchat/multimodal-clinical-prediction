"""Build model-independent, admission-linked demographic study manifests.

Run locally with authorized MIMIC data. Do not publish patient-level outputs.
Official splits and existing patient-wise CV folds are preserved unchanged.

Links patients to their racial groups via MIMIC-IV admissions.csv
and study-level parquet files create by build_diagnosis_dataset.py & build_mortality_dataset.py.

Example usage:
    python race_mapping.py --outcomes pneumonia mortality_48h 
        --race-file admissions.csv --out-dir race_mappings

Study-level Parquet files in proposed repo directory:
    python race_mapping.py --outcomes pneumonia mortality_48h 
        --race-file admissions.csv.gz --diagnostic-data-dir derived/multimodal 
        --mortality-data-dir derived/mortality --out-dir race_mappings 
"""
import argparse
import json
from pathlib import Path

import pandas as pd

OUTCOMES = ("pneumonia", "pneumothorax", "mortality_48h")
KEYS = ["subject_id", "study_id"]
ADMISSION_KEYS = ["subject_id", "hadm_id"]

def collapse_race(race):
    """Consolidate MIMIC-IV recorded race/ethnicity categories."""

    if pd.isna(race):
        return "Unknown / not reported"

    race = str(race).strip().upper()

    if race == "WHITE" or race.startswith("WHITE -"):
        return "White"

    if race.startswith("BLACK/"):
        return "Black"

    if race == "ASIAN" or race.startswith("ASIAN -"):
        return "Asian"

    if race.startswith("HISPANIC"):
        return "Hispanic/Latino"

    if race == "AMERICAN INDIAN/ALASKA NATIVE":
        return "American Indian/Alaska Native"

    if race == "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER":
        return "Native Hawaiian/Pacific Islander"

    if race == "MULTIPLE RACE/ETHNICITY":
        return "Multiracial"

    if race in {
        "UNKNOWN",
        "UNABLE TO OBTAIN",
        "PATIENT DECLINED TO ANSWER",
        "",
    }:
        return "Unknown / not reported"

    if race in {
        "OTHER",
        "PORTUGUESE",
        "SOUTH AMERICAN",
    }:
        return "Other / unspecified"

    return "Unmapped"

def require(condition, message):
    if not condition:
        raise ValueError(message)


def link_race(studies, admissions, outcome, n_folds=5):
    """Validate the existing study cohort and join its linked admission."""
    columns = KEYS + ["hadm_id", "split", "cv_fold", outcome]
    df = studies[columns].copy().rename(columns={outcome: "y_true"})
    require(not df.empty, f"{outcome}: empty study cohort")
    require(not df.isna().any().any(), f"{outcome}: missing required values")
    require(not df.duplicated(KEYS).any(), f"{outcome}: duplicate study keys")
    require(df.y_true.isin([0, 1]).all(), f"{outcome}: nonbinary labels")
    require(df.split.isin(["train", "validate", "test"]).all(),
            f"{outcome}: invalid official split")
    test = df.split.eq("test")
    require(df.loc[test, "cv_fold"].eq(-1).all(),
            f"{outcome}: test fold must be -1")
    require(df.loc[~test, "cv_fold"].isin(range(n_folds)).all(),
            f"{outcome}: invalid development fold")
    require(df.groupby("subject_id").cv_fold.nunique().le(1).all(),
            f"{outcome}: patient crosses CV folds or development/test")
    for col in KEYS + ["hadm_id"]:
        numeric = pd.to_numeric(df[col], errors="raise")
        require(numeric.mod(1).eq(0).all(), f"{outcome}: invalid {col}")
        df[col] = numeric.astype("int64")
    require(not df.duplicated(KEYS).any(), f"{outcome}: duplicate normalized study keys")
    df["cv_fold"] = df.cv_fold.astype(int)
    df["y_true"] = df.y_true.astype(int)
    linked = df.merge(admissions, on=ADMISSION_KEYS, how="left",
                      validate="many_to_one", indicator="admission_link")
    unmatched = linked.admission_link.ne("both").sum()
    require(unmatched == 0,
            f"{outcome}: {unmatched:,}/{len(df):,} studies have no matching admission")
    require(len(linked) == len(df), f"{outcome}: linkage changed cohort size")
    linked["race_group"] = linked.race.map(collapse_race)
    linked["race_inconsistent"] = (
        linked.groupby("subject_id").race_group.transform("nunique").gt(1)
    )
    return linked[KEYS + ["hadm_id", "split", "cv_fold", "y_true",
                         "race", "race_group", "admission_link", "race_inconsistent"]]


def summarize_subgroups(df, outcome, partition_type, partition):
    records = []
    for race, group in df.groupby("race_group", sort=True):
        positive = group[group.y_true.eq(1)]
        negative = group[group.y_true.eq(0)]
        records.append({
            "outcome": outcome,
            "partition_type": partition_type,
            "partition": partition,
            "race_group": race,
            "n_studies": len(group),
            "n_patients": group.subject_id.nunique(),
            "n_admissions": group[ADMISSION_KEYS].drop_duplicates().shape[0],
            "positive_studies": len(positive),
            "negative_studies": len(negative),
            "positive_patients": positive.subject_id.nunique(),
            "negative_patients": negative.subject_id.nunique(),
            "positive_admissions": positive[ADMISSION_KEYS].drop_duplicates().shape[0],
            "negative_admissions": negative[ADMISSION_KEYS].drop_duplicates().shape[0],
            "prevalence": group.y_true.mean(),
            "inconsistent_race_patients": group.loc[group.race_inconsistent, "subject_id"].nunique(),
        })
    return records


def coverage(df, outcome):
    records = summarize_subgroups(df, outcome, "overall", "all")
    # OOF eligibility = pooled development set; actual prediction coverage
    # must be verified later by evaluate_fairness.py.
    for name, mask in [("oof", df.cv_fold.ge(0)), ("test", df.cv_fold.eq(-1))]:
        records.extend(summarize_subgroups(df[mask], outcome, "evaluation", name))
    for split, group in df.groupby("split"):
        records.extend(summarize_subgroups(group, outcome, "official_split", split))
    for fold, group in df[df.cv_fold.ge(0)].groupby("cv_fold"):
        records.extend(summarize_subgroups(group, outcome, "cv_fold", str(fold)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--race-file", type=Path, default=Path("admissions.csv"))
    parser.add_argument("--diagnostic-data-dir", type=Path, default=Path("."))
    parser.add_argument("--mortality-data-dir", type=Path, default=Path("."))
    parser.add_argument("--pneumonia-parquet", type=Path)
    parser.add_argument("--pneumothorax-parquet", type=Path)
    parser.add_argument("--mortality-parquet", type=Path)
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES,
                        default=["pneumonia", "mortality_48h"])
    parser.add_argument("--out-dir", type=Path, default=Path("race_mappings"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    require(args.n_folds >= 2, "--n-folds must be at least 2")
    outcomes = list(dict.fromkeys(args.outcomes))
    overrides = {"pneumonia": args.pneumonia_parquet,
                 "pneumothorax": args.pneumothorax_parquet,
                 "mortality_48h": args.mortality_parquet}
    paths = {
        o: overrides[o] or (
            (args.mortality_data_dir if o == "mortality_48h" else args.diagnostic_data_dir)
            / f"multimodal_{o}_studies.parquet"
        ) for o in outcomes
    }
    names = [f"{o}_race_mapping.csv" for o in outcomes] + [
        "race_category_mapping.csv", "demographic_coverage.csv",
        "race_mapping_report.txt", "race_mapping_metadata.json"]
    if not args.overwrite:
        existing = [name for name in names if (args.out_dir / name).exists()]
        require(not existing, f"Output exists: {existing}. Use --overwrite or another directory.")

    admissions = pd.read_csv(args.race_file, usecols=ADMISSION_KEYS + ["race"],
                             dtype={"subject_id": "int64", "hadm_id": "int64", "race": "string"})
    require(not admissions.duplicated(ADMISSION_KEYS).any(), "Duplicate admissions keys")
    # Preserve original categories, including missing records, in the crosswalk.
    category_map = admissions.assign(race_group=admissions.race.map(collapse_race))
    category_map = (category_map.groupby(["race", "race_group"], dropna=False)
                    .size().rename("n_admissions").reset_index())
    linked = {}
    records = []
    report = ["Admission-linked demographic coverage",
              "OOF denotes eligible development studies, not verified predictions.",
              "Patient/admission counts can overlap across race groups and outcome classes.",
              "Missing recorded race is distinct from failed admission linkage.",
              "Race inconsistency is assessed within each outcome across included admissions."]
    metadata = {"race_file": str(args.race_file), "n_folds": args.n_folds,
                "outcomes": {}, "study_keys": KEYS, "admission_keys": ADMISSION_KEYS,
                "race_inconsistent_definition": "More than one consolidated group across included studies, including unknown.",
                "oof_definition": "Eligible development studies with existing nonnegative cv_fold."}
    for outcome, path in paths.items():
        print(f"Linking {outcome}: {path}")
        studies = pd.read_parquet(path, columns=KEYS + ["hadm_id", "split", "cv_fold", outcome])
        df = link_race(studies, admissions, outcome, args.n_folds)
        linked[outcome] = df
        records.extend(coverage(df, outcome))
        info = {
            "source": str(path),
            "n_studies": len(df),
            "n_patients": int(df.subject_id.nunique()),
            "n_oof_eligible": int(df.cv_fold.ge(0).sum()),
            "n_test": int(df.cv_fold.eq(-1).sum()),
            "n_unmatched": 0,
            "n_unknown_race": int(df.race_group.eq("Unknown / not reported").sum()),
            "n_unmapped_race": int(df.race_group.eq("Unmapped").sum()),
            "n_inconsistent_patients": int(df.loc[df.race_inconsistent, "subject_id"].nunique()),
        }
        metadata["outcomes"][outcome] = info
        report.append(f"{outcome}\n" + "\n".join(f"{k}: {v}" for k, v in info.items()))
        if info["n_unmapped_race"]:
            print(f"WARNING: {outcome} has unmapped race categories; see crosswalk.")

    counts = pd.DataFrame(records)
    for outcome in outcomes:
        for cohort in ["oof", "test"]:
            table = counts[(counts.outcome == outcome) &
                           (counts.partition_type == "evaluation") &
                           (counts.partition == cohort)]
            report.append(f"{outcome}: {cohort}\n" + table.to_string(index=False))
    # No files written until all requested outcomes pass validation.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for outcome, df in linked.items():
        df.to_csv(args.out_dir / f"{outcome}_race_mapping.csv", index=False)
    category_map.to_csv(args.out_dir / "race_category_mapping.csv", index=False)
    counts.to_csv(args.out_dir / "demographic_coverage.csv", index=False)
    (args.out_dir / "race_mapping_report.txt").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    (args.out_dir / "race_mapping_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved demographic manifests and coverage reports to {args.out_dir}")


if __name__ == "__main__":
    main()
