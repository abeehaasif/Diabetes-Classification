
import pandas as pd
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# create three models
models = {
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = []

# train and evaluate each model
for name, model in models.items():

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    # display confusion matrix as a labelled table
    matrix = confusion_matrix(y_test, predictions)

    matrix_table = pd.DataFrame(
        matrix,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)
    print("\nConfusion Matrix:")
    print(matrix_table.to_string())

    # store results
    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100
    })

    # save trained model
    joblib.dump(model, f"models/{name.replace(' ', '_')}.pkl")

# sisplay model comparison
comparison = pd.DataFrame(results)

comparison[["Accuracy", "Precision", "Recall"]] = (
    comparison[["Accuracy", "Precision", "Recall"]].round(2)
)

comparison.to_csv("results/model_comparison.csv", index=False)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)
print(comparison.to_string(index=False))

print("\nAll models trained and saved successfully!")
