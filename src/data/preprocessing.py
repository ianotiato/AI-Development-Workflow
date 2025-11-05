# Create data preprocessing modu
"""Data Preprocessing Module for Patient Readmission Prediction
Handles data cleaning, feature engineering, and preparation for model training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer_num = SimpleImputer(strategy='median')
        self.imputer_cat = SimpleImputer(strategy='most_frequent')
        self.encoder = OneHotEncoder(handle_unknown='ignore')

    def load_data(self, filepath):
        """
        Load patient data from CSV file
        """
        try:
            data = pd.read_csv(filepath)
            print(
                f"Data loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
            return data
        except FileNotFoundError:
            print("File not found. Please check the file path.")
            return None

    def handle_missing_values(self, data, numerical_cols, categorical_cols):
        """
        Handle missing values in numerical and categorical columns
        """
        # Impute numerical columns
        if numerical_cols:
            data[numerical_cols] = self.imputer_num.fit_transform(
                data[numerical_cols])

        # Impute categorical columns
        if categorical_cols:
            data[categorical_cols] = self.imputer_cat.fit_transform(
                data[categorical_cols])

        return data

    def engineer_features(self, data):
        """
        Create new features for the readmission prediction model
        """
        # Example feature engineering steps
        if 'age' in data.columns:
            data['age_group'] = pd.cut(data['age'],
                                       bins=[0, 30, 50, 70, 100],
                                       labels=['young', 'middle', 'senior', 'elderly'])

        if 'length_of_stay' in data.columns:
            data['extended_stay'] = (data['length_of_stay'] > 7).astype(int)

        return data

    def preprocess_data(self, data, target_column='readmitted'):
        """
        Complete preprocessing pipeline
        """
        # Separate features and target
        X = data.drop(columns=[target_column])
        y = data[target_column]

        # Identify column types
        numerical_cols = X.select_dtypes(
            include=['int64', 'float64']).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

        # Handle missing values
        X = self.handle_missing_values(X, numerical_cols, categorical_cols)

        # Feature engineering
        X = self.engineer_features(X)

        # Update categorical columns after feature engineering
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

        # Encode categorical variables
        if categorical_cols:
            encoded_features = self.encoder.fit_transform(X[categorical_cols])
            encoded_df = pd.DataFrame(encoded_features.toarray(),
                                      columns=self.encoder.get_feature_names_out(categorical_cols))

            # Combine with numerical features
            X_numerical = X[numerical_cols].reset_index(drop=True)
            X_processed = pd.concat([X_numerical, encoded_df], axis=1)
        else:
            X_processed = X[numerical_cols]

        # Scale numerical features
        if numerical_cols:
            X_processed[numerical_cols] = self.scaler.fit_transform(
                X_processed[numerical_cols])

        return X_processed, y


# Example usage
if __name__ == "__main__":
    # Sample test data creation
    sample_data = pd.DataFrame({
        'age': [45, 67, 34, 72, 56],
        'length_of_stay': [3, 10, 2, 15, 5],
        'previous_admissions': [1, 3, 0, 5, 2],
        'diagnosis': ['A', 'B', 'A', 'C', 'B'],
        'readmitted': [0, 1, 0, 1, 0]
    })

    preprocessor = DataPreprocessor()
    X_processed, y = preprocessor.preprocess_data(sample_data)

    print("Processed Features Shape:", X_processed.shape)
    print("Target Shape:", y.shape)
