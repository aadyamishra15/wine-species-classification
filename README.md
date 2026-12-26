# Wine Species Classification

A beginner-friendly supervised machine learning project that predicts which of three wine cultivars a sample belongs to using its measured chemical properties.

> This is a data-science classification exercise using a public research dataset. It does not assess drinking quality or make recommendations about consuming alcohol.

## Project overview

The project uses the **Wine Recognition dataset** bundled with scikit-learn. Each row represents a sample described by 13 numeric chemical measurements. The target is one of three cultivars.

### Machine learning methods

1. **Decision Tree Classifier** — learns decision rules by splitting the feature space.
2. **K-Nearest Neighbors (KNN)** — predicts a class using the closest training samples. Standardisation is applied because KNN is distance-based.

Both models use the same stratified 80/20 train-test split so their results can be compared fairly.

## Repository structure

```text
wine_species_classification/
├── data/
│   └── wine_dataset.csv
├── outputs/                 # Created when the script runs
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

From the project folder:

```bash
python main.py
```

The program prints dataset information, model accuracy, and classification reports. It also creates these files in `outputs/`:

- `decision_tree_confusion_matrix.png`
- `knn_k5_confusion_matrix.png`
- `accuracy_comparison.png`
- `model_comparison.csv`

## Workflow

1. Load and inspect the dataset.
2. Check the class distribution and missing values.
3. Separate input features from the target label.
4. Split the data into training and testing sets.
5. Train Decision Tree and KNN models.
6. Evaluate both models using accuracy, precision, recall, F1-score, and confusion matrices.
7. Compare model performance.

## Dataset features

The 13 input features are numeric measurements such as alcohol, malic acid, ash, magnesium, and several phenolic and colour-related measurements. The dataset has three target classes.

## Notes

- `random_state=42` makes the train-test split reproducible.
- `stratify=y` keeps the class proportions similar in the training and testing sets.
- KNN uses `StandardScaler` inside a pipeline to prevent features with larger numeric scales from dominating distance calculations.
- Accuracy can vary if you change the split or model settings. Do not claim a result without running the code.

## Future improvements

- Tune the number of neighbours (`k`) for KNN.
- Try cross-validation.
- Add feature-importance analysis for the Decision Tree.
- Compare additional classifiers such as Random Forest or Support Vector Machines.
