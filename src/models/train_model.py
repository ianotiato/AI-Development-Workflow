# Create model training module
"""
Model Training Module for Patient Readmission Prediction
Handles model training, validation, and evaluation
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


class ReadmissionPredictor:
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:
            raise ValueError("Unsupported model type")

        self.is_trained = False

    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train the model with provided data
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        print(f"Training Accuracy: {train_score:.4f}")
        print(f"Testing Accuracy: {test_score:.4f}")

        # Additional evaluation metrics
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        # AUC-ROC score
        auc_score = roc_auc_score(y_test, y_pred_proba)
        print(f"AUC-ROC Score: {auc_score:.4f}")

        return X_test, y_test, y_pred, y_pred_proba

    def evaluate_model(self, X_test, y_test, y_pred):
        """
        Comprehensive model evaluation
        """
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        self.plot_confusion_matrix(cm)

        # Feature importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            self.plot_feature_importance(X_test.columns)

    def plot_confusion_matrix(self, cm):
        """
        Plot confusion matrix
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix - Patient Readmission Prediction')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig('docs/images/confusion_matrix.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(self, feature_names, top_n=10):
        """
        Plot top N feature importances
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1]

            plt.figure(figsize=(10, 6))
            plt.title(f'Top {top_n} Feature Importances')
            plt.bar(range(top_n), importances[indices[:top_n]])
            plt.xticks(range(top_n), [feature_names[i]
                       for i in indices[:top_n]], rotation=45)
            plt.tight_layout()
            plt.savefig('docs/images/feature_importance.png',
                        dpi=300, bbox_inches='tight')
            plt.show()

    def predict(self, X):
        """
        Make predictions on new data
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Get prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        return self.model.predict_proba(X)

    def save_model(self, filepath):
        """
        Save trained model to file
        """
        if self.is_trained:
            joblib.dump(self.model, filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No trained model to save")

    def load_model(self, filepath):
        """
        Load pre-trained model from file
        """
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")


# Example usage and testing
if __name__ == "__main__":
    # Generate sample data for demonstration
    np.random.seed(42)
    n_samples = 1000

    # Simulate patient data
    sample_data = pd.DataFrame({
        'age': np.random.randint(18, 90, n_samples),
        'length_of_stay': np.random.randint(1, 30, n_samples),
        'previous_admissions': np.random.randint(0, 10, n_samples),
        'comorbidity_score': np.random.randn(n_samples) * 2 + 5,
        'lab_value_1': np.random.randn(n_samples),
        'lab_value_2': np.random.randn(n_samples)
    })

    # Simulate target variable (readmission)
    # Higher age, longer stay, more admissions increase readmission probability
    readmission_prob = (
        0.1 +
        0.002 * sample_data['age'] +
        0.03 * sample_data['length_of_stay'] +
        0.05 * sample_data['previous_admissions'] +
        0.1 * (sample_data['comorbidity_score'] > 5).astype(int)
    )
    sample_data['readmitted'] = np.random.binomial(
        1, np.clip(readmission_prob, 0, 1))

    # Initialize and train model
    predictor = ReadmissionPredictor()

    # Prepare features and target
    X = sample_data.drop('readmitted', axis=1)
    y = sample_data['readmitted']

    print("Class distribution:")
    print(y.value_counts())

    # Train model
    X_test, y_test, y_pred, y_pred_proba = predictor.train(X, y)

    # Evaluate model
    predictor.evaluate_model(X_test, y_test, y_pred)

    # Save model
    predictor.save_model('src/models/readmission_model.joblib')
