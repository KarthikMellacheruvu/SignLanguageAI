import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

def main():
    dataset_path = "data/processed/development.csv"
    data = pd.read_csv(dataset_path)

    X = data.drop(columns=["label", "session_id"])
    y = data["label"]
    groups = data["session_id"]
    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )
    for fold, (train_index, val_index) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        X_train = X.iloc[train_index]
        X_val = X.iloc[val_index]

        y_train = y.iloc[train_index]
        y_val = y.iloc[val_index]

        print(f"\n--- Fold {fold} ---")
        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))

        print("Training distribution:")
        print(y_train.value_counts())

        print("Validation distribution:")
        print(y_val.value_counts())

        # Check for recording session overlap
        train_groups = set(groups.iloc[train_index])
        val_groups = set(groups.iloc[val_index])

        print("Overlapping sessions:", train_groups & val_groups)
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        print(f"KNN Accuracy: {accuracy * 100:.2f}%")

    print("Features:", X.shape)
    print("Labels:", y.shape)


if __name__ == "__main__":
    main()


