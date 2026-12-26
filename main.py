"""
Wine Species Classification
Predicts one of three wine cultivars from measured chemical properties.
The dataset is the public Wine Recognition dataset bundled with scikit-learn.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "wine_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load and inspect the dataset
    data = pd.read_csv(DATA_PATH)
    print("\n--- Dataset preview ---")
    print(data.head())
    print("\nDataset shape:", data.shape)
    print("\nMissing values:", int(data.isnull().sum().sum()))
    print("\nClass distribution:")
    print(data["target_name"].value_counts())

    # 2. Separate features and target
    X = data.drop(columns=["target", "target_name"])
    y = data["target"]

    # 3. Create reproducible training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Define two models. Scaling is especially important for KNN.
    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, random_state=42
        ),
        "KNN (k=5)": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),
    }

    results = {}

    # 5. Train, predict, and evaluate each model
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = accuracy

        print(f"\n--- {name} ---")
        print(f"Accuracy: {accuracy:.3f} ({accuracy:.1%})")
        print(classification_report(
            y_test,
            predictions,
            target_names=["Cultivar 0", "Cultivar 1", "Cultivar 2"],
            zero_division=0
        ))

        matrix = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(6, 4))
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Cultivar 0", "Cultivar 1", "Cultivar 2"],
            yticklabels=["Cultivar 0", "Cultivar 1", "Cultivar 2"]
        )
        plt.title(f"Confusion Matrix — {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plt.savefig(OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

    # 6. Compare model accuracy
    comparison = pd.DataFrame(
        {"Model": list(results.keys()), "Accuracy": list(results.values())}
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(comparison["Model"], comparison["Accuracy"])
    plt.ylim(0, 1.05)
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=150)
    plt.close()

    print("\n--- Model comparison ---")
    print(comparison.to_string(index=False))
    print(f"\nCharts and comparison saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
