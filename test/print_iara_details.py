"""
IARA-OS: number of recordings per class for each ship selection.
"""
import pandas as pd

import lps_ml.datasets as ml_db
import lps_ml.datasets.iara as ml_iara
import lps_ml.core.selection as ml_sel
import lps_ml.utils.general as ml_utils

import acoustic_simulator.default as as_default

LABELS = {0: "Support", 1: "Cargo"}

SELECTIONS = {
    "iara-identified": ml_iara.CargoShipClassifier.IDENTIFIED,
    "iara-similar": ml_iara.CargoShipClassifier.SIMILAR,
    "iara-general": ml_iara.CargoShipClassifier.GENERAL,
}

TARGET_COLUMN = ml_sel.Target.DEFAULT_TARGET_HEADER


def _main():
    file_processor = as_default.get_file_processor()
    cv = as_default.get_cv()

    rows = []
    for name, selector in SELECTIONS.items():

        dm = ml_db.IARA(
            file_processor=file_processor,
            data_collection=ml_iara.DC.OS,
            cv=cv,
            selection=selector.as_selector(),
        )

        df = dm.to_df()

        if TARGET_COLUMN not in df.columns:
            raise KeyError(f"'{TARGET_COLUMN}' not found. Columns: {list(df.columns)}")

        counts = df[TARGET_COLUMN].value_counts()
        n_cargo = int(counts.get(1, 0))
        n_support = int(counts.get(0, 0))
        total = n_cargo + n_support

        rows.append({
            "Subset": name,
            "Cargo (n_files)": n_cargo,
            "Support (n_files)": n_support,
            "Total": total,
            "Cargo (%)": f"{100 * n_cargo / total:.1f}" if total else "-",
        })

    table = pd.DataFrame(rows).set_index("Subset")

    print(ml_utils.format_header(60, "IARA-OS recordings per class"))
    print(table.to_string())
    print(ml_utils.format_header(60))


if __name__ == "__main__":
    _main()