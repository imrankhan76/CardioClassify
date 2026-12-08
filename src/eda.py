from pathlib import Path

import pandas as pd


def save_data_understanding(frame: pd.DataFrame, results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "first_value": frame.head(5).iloc[0] if len(frame) else None,
        }
    ).to_csv(results_dir / "unused_placeholder.csv", index=False)
    (results_dir / "unused_placeholder.csv").unlink()

    frame.head(5).to_csv(results_dir / "first_five_rows.csv", index=False)
    frame.tail(5).to_csv(results_dir / "last_five_rows.csv", index=False)
    pd.DataFrame({"column": frame.columns, "dtype": frame.dtypes.astype(str).values}).to_csv(
        results_dir / "column_types.csv", index=False
    )
    frame.describe(include="all").transpose().to_csv(results_dir / "statistical_summary.csv")
    frame.isna().sum().rename("missing_values").to_frame().to_csv(
        results_dir / "missing_values.csv"
    )

    duplicate_rows = int(frame.duplicated().sum())
    duplicate_ids = int(frame["id"].duplicated().sum()) if "id" in frame else None
    target_counts = frame["cardio"].value_counts().sort_index()
    target_counts.rename("count").to_frame().assign(
        proportion=target_counts / len(frame)
    ).to_csv(results_dir / "target_distribution.csv")

    categorical_columns = [
        column
        for column in ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
        if column in frame
    ]
    unique_rows = []
    for column in categorical_columns:
        for value, count in frame[column].value_counts(dropna=False).sort_index().items():
            unique_rows.append({"column": column, "value": value, "count": count})
    pd.DataFrame(unique_rows).to_csv(results_dir / "categorical_unique_values.csv", index=False)

    pd.DataFrame(
        {
            "metric": ["shape_rows", "shape_columns", "duplicate_rows", "duplicate_ids"],
            "value": [len(frame), len(frame.columns), duplicate_rows, duplicate_ids],
        }
    ).to_csv(results_dir / "dataset_quality_summary.csv", index=False)

    return {
        "shape": frame.shape,
        "missing_values": frame.isna().sum().to_dict(),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "target_distribution": target_counts.to_dict(),
    }
