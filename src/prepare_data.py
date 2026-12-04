from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "telco.csv"

    # Load the original dataset.
    df = pd.read_csv(data_path)

    # Convert TotalCharges to a numeric column.
    # Blank or invalid values become NaN.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    # X contains the inputs; y contains the answer we want to predict.
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Keep 20% of customers aside for the final test.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\n--- Features and target ---")
    print(f"Number of input features: {X.shape[1]}")
    print("Target: Churn (0 = No, 1 = Yes)")

    print("\n--- Train/test split ---")
    print(f"Training customers: {len(X_train)}")
    print(f"Test customers: {len(X_test)}")

    print("\n--- Churn rate in each split ---")
    print(f"Training set: {y_train.mean() * 100:.2f}%")
    print(f"Test set:     {y_test.mean() * 100:.2f}%")

    print("\n--- Missing TotalCharges values ---")
    print(f"Training set: {X_train['TotalCharges'].isna().sum()}")
    print(f"Test set:     {X_test['TotalCharges'].isna().sum()}")


if __name__ == "__main__":
    main()