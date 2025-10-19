#!/usr/bin/env python3
"""
Mini ECG Abnormality Classifier
Inspired by Sunfox Technologies' portable ECG devices
Classifies ECG signals as Normal or Abnormal using RandomForestClassifier
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import joblib
import os

class ECGAbnormalityClassifier:
    """ECG Abnormality Classifier for detecting heart rhythm abnormalities"""

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2
        )
        self.is_trained = False

    def load_data(self, data_path):
        """Load ECG dataset from the specified directory"""
        print("📊 Loading ECG dataset...")

        # Path to the dataset
        train_file = os.path.join(data_path, "mitbih_train.csv")
        test_file = os.path.join(data_path, "mitbih_test.csv")

        if not os.path.exists(train_file) or not os.path.exists(test_file):
            print("❌ Dataset files not found. Available files:")
            for file in os.listdir(data_path):
                print(f"   - {file}")
            return None, None, None, None

        # Load training data
        print("Loading training data...")
        train_data = pd.read_csv(train_file, header=None)
        print(f"Training data shape: {train_data.shape}")

        # Load test data
        print("Loading test data...")
        test_data = pd.read_csv(test_file, header=None)
        print(f"Test data shape: {test_data.shape}")

        # Separate features and labels
        # Last column is the label, rest are ECG signal features
        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values

        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values

        print(f"✅ Dataset loaded successfully!")
        print(f"Training samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
        print(f"Test samples: {X_test.shape[0]}")

        # Display label distribution
        unique_train, counts_train = np.unique(y_train, return_counts=True)
        print(f"\nTraining label distribution:")
        for label, count in zip(unique_train, counts_train):
            print(f"  Class {int(label)}: {count} samples")

        return X_train, y_train, X_test, y_test

    def convert_to_binary(self, y_train, y_test):
        """Convert multi-class labels to binary (Normal vs Abnormal)"""
        print("\n🔄 Converting labels to binary classification...")
        print("Mapping: 0 → Normal, 1-4 → Abnormal")

        # Convert to binary: 0 = Normal, 1-4 = Abnormal
        y_train_binary = (y_train != 0).astype(int)
        y_test_binary = (y_test != 0).astype(int)

        # Show distribution after conversion
        unique_train, counts_train = np.unique(y_train_binary, return_counts=True)
        print(f"\nBinary label distribution (Training):")
        for label, count in zip(unique_train, counts_train):
            label_name = "Normal" if label == 0 else "Abnormal"
            print(f"  {label_name} ({label}): {count} samples")

        unique_test, counts_test = np.unique(y_test_binary, return_counts=True)
        print(f"\nBinary label distribution (Test):")
        for label, count in zip(unique_test, counts_test):
            label_name = "Normal" if label == 0 else "Abnormal"
            print(f"  {label_name} ({label}): {count} samples")

        return y_train_binary, y_test_binary

    def train_model(self, X_train, y_train):
        """Train the RandomForestClassifier"""
        print("\n🌲 Training RandomForestClassifier...")

        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Calculate training accuracy
        train_predictions = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_predictions)

        print(f"✅ Model trained successfully!")
        print(f"Training Accuracy: {train_accuracy:.4f}")

    def evaluate_model(self, X_test, y_test):
        """Evaluate the model and generate classification report"""
        if not self.is_trained:
            print("❌ Model not trained yet!")
            return

        print("\n📈 Evaluating model performance...")

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy: {accuracy:.4f}")

        # Classification report
        print("\n📊 Classification Report:")
        target_names = ['Normal', 'Abnormal']
        report = classification_report(y_test, y_pred, target_names=target_names)
        print(report)

        # Confusion Matrix
        print("\n🔢 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print("              Predicted")
        print("              Normal  Abnormal")
        print(f"Actual Normal    {cm[0,0]:6d}    {cm[0,1]:6d}")
        print(f"    Abnormal     {cm[1,0]:6d}    {cm[1,1]:6d}")

        return y_pred

    def explain_prediction(self, prediction):
        """Explain the prediction in simple language"""
        if prediction == 0:
            return "✅ ECG appears normal. No abnormal patterns detected."
        else:
            return "⚠️ ECG shows signs of abnormality. Please consult a doctor."

    def predict_sample(self, X_test, y_test, sample_index=0):
        """Run prediction on a sample ECG signal"""
        if not self.is_trained:
            print("❌ Model not trained yet!")
            return

        if sample_index >= len(X_test):
            sample_index = 0

        print(f"\n🔍 Analyzing sample ECG signal (Index: {sample_index})...")

        # Get sample
        sample_ecg = X_test[sample_index:sample_index+1]
        actual_label = y_test[sample_index]

        # Make prediction
        predicted_label = self.model.predict(sample_ecg)[0]
        prediction_proba = self.model.predict_proba(sample_ecg)[0]

        # Results
        print(f"📊 Prediction Results:")
        print(f"   Predicted Label: {'Normal' if predicted_label == 0 else 'Abnormal'} ({predicted_label})")
        print(f"   Actual Label: {'Normal' if actual_label == 0 else 'Abnormal'} ({actual_label})")
        print(f"   Confidence: Normal={prediction_proba[0]:.3f}, Abnormal={prediction_proba[1]:.3f}")
        print(f"   Result: {'✅ Correct' if predicted_label == actual_label else '❌ Incorrect'}")

        # Explanation
        explanation = self.explain_prediction(predicted_label)
        print(f"\n💬 Explanation: {explanation}")

        return predicted_label, actual_label, explanation

    def save_model(self, filepath="ecg_model.joblib"):
        """Save the trained model using joblib"""
        if not self.is_trained:
            print("❌ Model not trained yet!")
            return

        print(f"\n💾 Saving model to {filepath}...")
        joblib.dump(self.model, filepath)
        print("✅ Model saved successfully!")

    def load_model(self, filepath="ecg_model.joblib"):
        """Load a pre-trained model"""
        if os.path.exists(filepath):
            print(f"📂 Loading model from {filepath}...")
            self.model = joblib.load(filepath)
            self.is_trained = True
            print("✅ Model loaded successfully!")
        else:
            print(f"❌ Model file {filepath} not found!")


def main():
    """Main execution function"""
    print("🫀 ECG Abnormality Classifier - Inspired by Sunfox Technologies")
    print("=" * 60)

    # Initialize classifier
    classifier = ECGAbnormalityClassifier()

    # Data path
    data_path = "/mnt/c/Users/KritishJaitely/.cache/kagglehub/datasets/shayanfazeli/heartbeat/versions/1"

    # Load data
    X_train, y_train, X_test, y_test = classifier.load_data(data_path)

    if X_train is None:
        print("❌ Failed to load data. Please check the dataset path.")
        return

    # Convert to binary classification
    y_train_binary, y_test_binary = classifier.convert_to_binary(y_train, y_test)

    # Train model
    classifier.train_model(X_train, y_train_binary)

    # Evaluate model
    y_pred = classifier.evaluate_model(X_test, y_test_binary)

    # Run sample predictions
    print("\n" + "=" * 60)
    print("🔬 Sample Predictions")
    print("=" * 60)

    # Test multiple samples
    for i in [0, 100, 500, 1000]:
        if i < len(X_test):
            classifier.predict_sample(X_test, y_test_binary, i)
            print("-" * 40)

    # Save model
    classifier.save_model("ecg_abnormality_model.joblib")

    print("\n🎉 ECG Abnormality Classifier completed successfully!")
    print("This demonstrates basic ECG abnormality detection similar to")
    print("what might be used in portable ECG devices like those by Sunfox Technologies.")


if __name__ == "__main__":
    main()