import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
import xgboost as xgb
import joblib


def main():
    # ==============================
    # Load Data
    # ==============================
    df = pd.read_csv("data.csv")

    # ==============================
    # Preprocessing
    # ==============================
    df.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)

    # Force diagnosis to integers (0 = Benign, 1 = Malignant)
    df['diagnosis'] = df['diagnosis'].map({"M": 1, "B": 0}).astype(int)

    # ==============================
    # Features & Target
    # ==============================
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"].values

    # ==============================
    # Outlier Removal
    # ==============================
    lof = LocalOutlierFactor()
    lof.fit(X)

    scores = lof.negative_outlier_factor_
    outliers = scores < -2.5

    X = X[~outliers]
    y = y[~outliers]

    # Double-check labels
    print("y dtype:", y.dtype)
    print("Unique labels:", np.unique(y))

    # ==============================
    # Train-Test Split
    # ==============================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ==============================
    # Scaling
    # ==============================
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ==============================
    # Models
    # ==============================
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=2),
        "SVM": SVC(probability=True),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(n_estimators=60),
        "Gradient Boosting": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "XGBoost": xgb.XGBClassifier(eval_metric='logloss')
    }

    # ==============================
    # Train & Evaluate
    # ==============================
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        print(f"{name}: {acc:.4f}")

    # ==============================
    # Best Model
    # ==============================
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]

    print("\nBest Model:", best_model_name)

    # ==============================
    # Visualization
    # ==============================
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(results.keys()), y=list(results.values()))
    plt.xticks(rotation=45)
    plt.ylabel("Accuracy")
    plt.title("Model Comparison")
    plt.show()

    # ==============================
    # Save Best Model & Scaler
    # ==============================
    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Best model saved as best_model.pkl")
    print("Scaler saved as scaler.pkl")

    # ==============================
    # Sample Prediction
    # ==============================
    sample = np.array([
        13.54,14.36,87.46,566.3,0.09779,0.08129,0.06664,0.04781,0.1885,0.05766,
        0.2699,0.7886,2.058,23.56,0.008462,0.0146,0.02387,0.01315,0.0198,0.0023,
        15.11,19.26,99.7,711.2,0.144,0.1773,0.239,0.1288,0.2977,0.07259
    ]).reshape(1, -1)

    sample = scaler.transform(sample)

    prediction = best_model.predict(sample)

    if prediction[0] == 1:
        print("Prediction: Malignant")
    else:
        print("Prediction: Benign")


if __name__ == "__main__":
    main()
