from pathlib import Path

import pandas as pd


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "telco.csv"

    df = pd.read_csv(data_path)

    # Convert TotalCharges to numbers for inspection.
    # Values that cannot be converted become NaN (missing).
    total_charges_numeric = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    invalid_charges = total_charges_numeric.isna()

    print("\n--- TotalCharges values that could not be converted ---")
    print(f"Number of affected rows: {invalid_charges.sum()}")

    if invalid_charges.any():
        columns = ["customerID", "tenure", "TotalCharges", "Churn"]
        print(df.loc[invalid_charges, columns].to_string(index=False))

    print("\n--- Duplicate customer IDs ---")
    print(df["customerID"].duplicated().sum())

    print("\n--- Churn by contract type ---")
    contract_counts = pd.crosstab(df["Contract"], df["Churn"])
    print(contract_counts)

    print("\n--- Churn percentage by contract type ---")
    contract_percentages = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index",
    ) * 100
    print(contract_percentages.round(2))


if __name__ == "__main__":
    main()