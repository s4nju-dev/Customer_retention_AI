from pathlib import Path

import pandas as pd


def main():
    # Find the project folder, even if the script is run from another directory.
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "telco.csv"

    # Load the CSV file into a pandas DataFrame.
    df = pd.read_csv(data_path)

    print("\n--- Dataset size ---")
    print(f"Rows (customers): {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n--- First 5 customers ---")
    print(df.head(6).to_string())

    print("\n--- Column names and data types ---")
    print(df.dtypes)

    print("\n--- Missing values per column ---")
    print(df.isna().sum())

    print("\n--- Churn counts ---")
    print(df["Churn"].value_counts())

    print("\n--- Churn percentages ---")
    print((df["Churn"].value_counts(normalize=True) * 100).round(2))


if __name__ == "__main__":
    main()