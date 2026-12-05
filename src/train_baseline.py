from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)

def main():
    # 1. Load the dataset.
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "telco.csv"

    df = pd.read_csv(data_path)

    # 2. Convert TotalCharges to numbers.
    # Values that cannot be converted become missing values.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    # 3. Separate model inputs (X) and the answer (y).
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # 4. Put 20% of customers aside for the final test.
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 5. Split the remaining customers into training and validation.
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=42,
        stratify=y_development,
    )

    # 6. Identify numeric and categorical columns.
    numeric_columns = X_train.select_dtypes(include="number").columns
    categorical_columns = X_train.select_dtypes(exclude="number").columns

    # 7. Prepare numeric columns.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # 8. Prepare categorical columns.
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # 9. Apply the correct preparation to each column type.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    # 10. Combine preprocessing and the model.
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    # 11. Train using only the training set.
    model.fit(X_train, y_train)

    # 12. Predict and evaluate on the validation set.
    predictions = model.predict(X_validation)

    print("\n--- Dataset split ---")
    print(f"Training customers:   {len(X_train)}")
    print(f"Validation customers: {len(X_validation)}")
    print(f"Test customers:       {len(X_test)} (kept aside)")

    print("\n--- Validation confusion matrix ---")
    print(confusion_matrix(y_validation, predictions))

    print("\n--- Validation classification report ---")
    print(
        classification_report(
            y_validation,
            predictions,
            target_names=["Stayed", "Churned"],
        )
    )
        # Get each customer's predicted score for class 1: churned.
    churn_scores = model.predict_proba(X_validation)[:, 1]

    print("\n--- Threshold comparison ---")

    for threshold in [0.30, 0.40, 0.50, 0.60]:
        # Flag customers whose scores meet or exceed the threshold.
        threshold_predictions = (churn_scores >= threshold).astype(int)

        flagged_count = threshold_predictions.sum()
        precision = precision_score(y_validation, threshold_predictions)
        recall = recall_score(y_validation, threshold_predictions)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Flagged: {flagged_count} | "
            f"Precision: {precision:.2f} | "
            f"Recall: {recall:.2f}"
        )

    # Evaluate the customers with the highest predicted churn scores.
    results = pd.DataFrame(
        {
            "churn_score": churn_scores,
            "actual_churn": y_validation.to_numpy(),
        }
    )
    top_100 = results.sort_values("churn_score", ascending=False).head(100)

    print("\n--- Top 100 customers ---")
    print(f"Customers who churned: {top_100['actual_churn'].sum()} out of 100")
    print(f"Precision@100: {top_100['actual_churn'].mean():.2%}")
    print(f"Overall validation churn rate: {y_validation.mean():.2%}")


if __name__ == "__main__":
    main()
