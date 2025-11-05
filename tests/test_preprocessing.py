# Create basic test file
"""
Test cases for data preprocessing
"""

from data.preprocessing import DataPreprocessor
import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestDataPreprocessor:
    def test_load_data(self):
        """Test data loading functionality"""
        preprocessor = DataPreprocessor()

        # Create test data
        test_data = pd.DataFrame({
            'age': [25, 30, 35],
            'length_of_stay': [2, 5, 7],
            'readmitted': [0, 1, 0]
        })

        # Save test data
        test_data.to_csv('test_data.csv', index=False)

        # Test loading
        loaded_data = preprocessor.load_data('test_data.csv')
        assert loaded_data is not None
        assert len(loaded_data) == 3

        # Clean up
        import os
        os.remove('test_data.csv')

    def test_handle_missing_values(self):
        """Test missing value handling"""
        preprocessor = DataPreprocessor()

        test_data = pd.DataFrame({
            'age': [25, np.nan, 35],
            'length_of_stay': [2, 5, np.nan],
            'diagnosis': ['A', 'B', None],
            'readmitted': [0, 1, 0]
        })

        processed = preprocessor.handle_missing_values(
            test_data,
            numerical_cols=['age', 'length_of_stay'],
            categorical_cols=['diagnosis']
        )

        assert not processed['age'].isnull().any()
        assert not processed['length_of_stay'].isnull().any()
        assert not processed['diagnosis'].isnull().any()

    def test_feature_engineering(self):
        """Test feature engineering"""
        preprocessor = DataPreprocessor()

        test_data = pd.DataFrame({
            'age': [25, 65, 75],
            'length_of_stay': [2, 8, 15]
        })

        engineered = preprocessor.engineer_features(test_data)

        assert 'age_group' in engineered.columns
        assert 'extended_stay' in engineered.columns


if __name__ == "__main__":
    pytest.main([__file__])
