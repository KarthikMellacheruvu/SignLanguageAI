import pandas as pd
import os


def main():
    dataset_path = "data/raw/landmarks.csv"
    data = pd.read_csv(dataset_path)

    # Inspect the dataset
    print(data.head())
    print(data.shape)
    print(data["label"].value_counts())
    print(data["session_id"].value_counts())

    test_session = "20261230_205809_644723"

    development_data = data[data["session_id"] != test_session]
    testing_data = data[data["session_id"] == test_session]

    print("\nDevelopment samples:", len(development_data))
    print("Testing samples:", len(testing_data))

    processed_folder = "data/processed"
    os.makedirs(processed_folder, exist_ok=True)

    development_data.to_csv(
        os.path.join(processed_folder, "development.csv"),
        index=False
    )

    testing_data.to_csv(
        os.path.join(processed_folder, "testing.csv"),
        index=False
    )

    print("\nDatasets saved successfully.")


if __name__ == "__main__":
    main()