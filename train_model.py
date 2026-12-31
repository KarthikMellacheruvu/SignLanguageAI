import joblib
import os
import time
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder

def benchmark_model(model, X_val, repetitions=100):
    prediction_times = []

    # Warm up the model
    model.predict(X_val.iloc[[0]])

    for i in range(repetitions):
        sample = X_val.iloc[[i % len(X_val)]]

        start_time = time.perf_counter()
        model.predict(sample)
        end_time = time.perf_counter()

        prediction_time = (end_time - start_time) * 1000
        prediction_times.append(prediction_time)

    return np.mean(prediction_times)

def benchmark_neural_network(model, X_val, scaler, repetitions=100):
    prediction_times = []
    model.eval()

    with torch.inference_mode():
        # Warm up the neural network
        sample = scaler.transform(X_val.iloc[[0]])
        tensor = torch.tensor(sample, dtype=torch.float32)
        model(tensor).argmax(dim=1)

        for i in range(repetitions):
            sample = X_val.iloc[[i % len(X_val)]]

            start_time = time.perf_counter()

            scaled_sample = scaler.transform(sample)
            tensor = torch.tensor(
                scaled_sample, dtype=torch.float32
            )
            prediction = model(tensor).argmax(dim=1).item()

            end_time = time.perf_counter()

            prediction_time = (end_time - start_time) * 1000
            prediction_times.append(prediction_time)

    return np.mean(prediction_times)

def main():
    dataset_path = "data/processed/development.csv"
    data = pd.read_csv(dataset_path)

    X = data.drop(columns=["label", "session_id"])
    y = data["label"]
    groups = data["session_id"]

    encoder = LabelEncoder()
    encoder.fit(["A", "B", "C", "L", "Y"])

    actual_labels = []
    knn_all_predictions = []
    rf_all_predictions = []
    svm_all_predictions = []
    nn_all_predictions = []
    feature_importances = []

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
        rf_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
        rf_model.fit(X_train, y_train)
        feature_importances.append(rf_model.feature_importances_)

        rf_predictions = rf_model.predict(X_val)

        rf_accuracy = accuracy_score(y_val, rf_predictions)

        print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
        # Support Vector Machine
        svm_model = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0)
        )
        svm_model.fit(X_train, y_train)
        svm_predictions = svm_model.predict(X_val)
        svm_accuracy = accuracy_score(y_val, svm_predictions)
        print(f"SVM Accuracy: {svm_accuracy * 100:.2f}%")
        # Standardize neural network inputs
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        # Convert features into tensors
        X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
        X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)

        # Convert labels into tensors
        y_train_tensor = torch.tensor(
            encoder.transform(y_train), dtype=torch.long
        )

        y_val_tensor = torch.tensor(
            encoder.transform(y_val), dtype=torch.long
        )

        print("Training tensor:", X_train_tensor.shape)
        print("Validation tensor:", X_val_tensor.shape)


        torch.manual_seed(42)

        # Build neural network
        neural_model = nn.Sequential(
            nn.Linear(63, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 5)
        )

        print(neural_model)

        total_parameters = sum(
            p.numel() for p in neural_model.parameters()
        )

        print("Trainable parameters:", total_parameters)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            neural_model.parameters(),
            lr=0.001
        )
        epochs = 100
        # Train the neural network
        neural_model.train()

        for epoch in range(epochs):

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = neural_model(X_train_tensor)

            # Calculate prediction error
            loss = criterion(outputs, y_train_tensor)

            # Backpropagation
            loss.backward()

            # Update weights and biases
            optimizer.step()

            # Display progress every 10 epochs
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")

            # Evaluate the neural network
        neural_model.eval()

        with torch.no_grad():
            val_outputs = neural_model(X_val_tensor)
            nn_predictions = val_outputs.argmax(dim=1)

            correct = (nn_predictions == y_val_tensor).sum().item()
            total = len(y_val_tensor)

            nn_accuracy = correct / total

        print(f"Neural Network Accuracy: {nn_accuracy * 100:.2f}%")
        print(f"Correct Predictions: {correct}/{total}")

        # Store predictions from the current fold
        actual_labels.extend(y_val.tolist())
        knn_all_predictions.extend(predictions.tolist())
        rf_all_predictions.extend(rf_predictions.tolist())
        svm_all_predictions.extend(svm_predictions.tolist())

        # Convert neural network predictions back into letters
        nn_letters = encoder.inverse_transform(nn_predictions.numpy())
        nn_all_predictions.extend(nn_letters.tolist())

        # Benchmark prediction speeds
        knn_time = benchmark_model(model, X_val)
        rf_time = benchmark_model(rf_model, X_val)
        svm_time = benchmark_model(svm_model, X_val)

        nn_time = benchmark_neural_network(
            neural_model, X_val, scaler
        )

        print("\n--- Prediction Speeds ---")
        print(f"KNN: {knn_time:.4f} ms")
        print(f"Random Forest: {rf_time:.4f} ms")
        print(f"SVM: {svm_time:.4f} ms")
        print(f"Neural Network: {nn_time:.4f} ms")

    # Compare classification performance
    model_predictions = {
        "KNN": knn_all_predictions,
        "Random Forest": rf_all_predictions,
        "SVM": svm_all_predictions,
        "Neural Network": nn_all_predictions
    }

    for model_name, model_preds in model_predictions.items():
        print(f"\n--- {model_name} Evaluation ---")

        matrix = confusion_matrix(
            actual_labels,
            model_preds,
            labels=encoder.classes_
        )

        print("Confusion Matrix:")
        print(pd.DataFrame(
            matrix,
            index=encoder.classes_,
            columns=encoder.classes_
        ))

        print("\nClassification Report:")
        print(classification_report(
            actual_labels,
            model_preds,
            labels=encoder.classes_,
            digits=4,
            zero_division=0
        ))

    # Average feature importance across all folds
    average_importance = np.mean(feature_importances, axis=0)

    importance_table = pd.DataFrame({
        "Feature": X.columns,
        "Importance": average_importance
    })

    importance_table = importance_table.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n--- Top 10 Most Important Features ---")
    print(importance_table.head(10).to_string(index=False))

    print("Features:", X.shape)
    print("Labels:", y.shape)

    # Train final Random Forest model
    final_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    final_model.fit(X, y)

    print("\nFinal Random Forest model trained successfully.")
    print("Training samples:", len(X))

    # Load reserved testing dataset
    test_data = pd.read_csv("data/processed/testing.csv")

    X_test = test_data.drop(columns=["label", "session_id"])
    y_test = test_data["label"]

    print("\n--- Testing Dataset ---")
    print("Testing samples:", len(X_test))
    print("Testing features:", X_test.shape)
    print("Letter distribution:")
    print(y_test.value_counts())

    # Verify recording sessions are separate
    overlapping_sessions = set(groups) & set(test_data["session_id"])

    print("Overlapping sessions:", overlapping_sessions)

    if overlapping_sessions:
        raise ValueError("Training and testing sessions overlap.")

    # Evaluate the final model
    test_predictions = final_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)

    correct_predictions = (test_predictions == y_test).sum()
    incorrect_predictions = len(y_test) - correct_predictions

    print("\n--- Final Model Evaluation ---")
    print(f"Testing Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Correct Predictions: {correct_predictions}")
    print(f"Incorrect Predictions: {incorrect_predictions}")

    test_matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=encoder.classes_
    )

    print("\nFinal Confusion Matrix:")
    print(pd.DataFrame(
        test_matrix,
        index=encoder.classes_,
        columns=encoder.classes_
    ))

    print("\nFinal Classification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=encoder.classes_,
        digits=4,
        zero_division=0
    ))


    # Create directory for trained models
    os.makedirs("models", exist_ok=True)

    # Save the trained Random Forest model
    model_path = "models/random_forest.joblib"
    joblib.dump(final_model, model_path)

    print("\nModel saved successfully.")
    print("Model location:", model_path)

    # Verify that the saved model works
    loaded_model = joblib.load(model_path)
    loaded_predictions = loaded_model.predict(X_test)

    if np.array_equal(test_predictions, loaded_predictions):
        print("Model verification successful.")
    else:
        raise ValueError("Saved model predictions do not match.")

if __name__ == "__main__":
    main()


