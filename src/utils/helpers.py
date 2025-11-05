# Create utility functions
"""
Utility functions for the AI Development Workflow project
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime


def save_metrics(metrics_dict, filepath='docs/model_metrics.json'):
    """
    Save model evaluation metrics to JSON file
    """
    with open(filepath, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath='docs/model_metrics.json'):
    """
    Load model evaluation metrics from JSON file
    """
    try:
        with open(filepath, 'r') as f:
            metrics = json.load(f)
        return metrics
    except FileNotFoundError:
        print("Metrics file not found")
        return {}


def calculate_business_impact(tp, fp, fn, cost_readmission=15000, cost_intervention=1000):
    """
    Calculate business impact of the model predictions
    """
    # Cost without model (all patients readmitted)
    cost_baseline = (tp + fn) * cost_readmission

    # Cost with model intervention
    cost_with_model = (tp * cost_intervention) + (fn * cost_readmission)

    savings = cost_baseline - cost_with_model

    return {
        'baseline_cost': cost_baseline,
        'model_cost': cost_with_model,
        'savings': savings,
        'savings_percentage': (savings / cost_baseline) * 100
    }


def validate_data_quality(data):
    """
    Basic data quality validation
    """
    quality_report = {
        'total_rows': len(data),
        'total_columns': len(data.columns),
        'missing_values': data.isnull().sum().sum(),
        'duplicate_rows': data.duplicated().sum(),
        'data_types': data.dtypes.to_dict()
    }

    # Check for obvious data quality issues
    numerical_cols = data.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        quality_report[f'{col}_range'] = {
            'min': data[col].min(),
            'max': data[col].max(),
            'mean': data[col].mean()
        }

    return quality_report


class ModelMonitor:
    """
    Simple class to monitor model performance over time
    """

    def __init__(self):
        self.performance_history = []

    def record_performance(self, metrics, timestamp=None):
        """
        Record model performance metrics
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        record = {
            'timestamp': timestamp,
            'metrics': metrics
        }
        self.performance_history.append(record)

    def detect_drift(self, window_size=10, threshold=0.05):
        """
        Simple concept drift detection
        """
        if len(self.performance_history) < window_size * 2:
            return "Insufficient data for drift detection"

        recent_performance = self.performance_history[-window_size:]
        older_performance = self.performance_history[-window_size*2:-window_size]

        # Compare average performance
        recent_avg = np.mean([r['metrics'].get('accuracy', 0)
                             for r in recent_performance])
        older_avg = np.mean([r['metrics'].get('accuracy', 0)
                            for r in older_performance])

        performance_change = abs(recent_avg - older_avg)

        if performance_change > threshold:
            return f"Possible concept drift detected. Performance change: {performance_change:.4f}"
        else:
            return f"No significant drift detected. Performance change: {performance_change:.4f}"
