"""Run from the project root with python -m analysis.train."""

from pathlib import Path

from .data import import_data
from .model import LogisticRegression


DATA = Path(__file__).resolve().parents[1] / "data" / "gadm_level2_with_duc.gpkg"
FEATURES = ["Tot_Pop"]


def main():
    train, val, _test, stats = import_data(DATA, FEATURES, return_stats=True)
    
    X_train, y_train = train[FEATURES].to_numpy(), train["target"].to_numpy()
    X_val, y_val = val[FEATURES].to_numpy(), val["target"].to_numpy()

    model = LogisticRegression(p=len(FEATURES), ld=0.00001)
    model.lr = 0.1
    model.train(X_train, y_train, X_val, y_val)
    model.stats = stats

    print(f"Steps: {model.step} | Training regions: {len(train)} | Validation regions: {len(val)}")
    print(f"Majority-class validation accuracy: {(y_val == train['target'].mode()[0]).mean():.4f}")
    for name, value in model.evaluate(X_val, y_val).items():
        if name == "confusion_matrix":
            print(f"{name} (rows actual, columns predicted):\n{value}")
        else:
            print(f"Validation {name}: {value:.4f}")


if __name__ == "__main__":
    print("Runnning main training script...")
    main()
