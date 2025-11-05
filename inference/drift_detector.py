"""
Simple data drift detection utility.
Compares incoming request statistics with training data statistics.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from collections import deque
import logging

logger = logging.getLogger(__name__)


class DriftDetector:
    """Simple drift detector using statistical comparison."""
    
    def __init__(
        self,
        training_stats: Dict[str, Dict[str, float]],
        window_size: int = 1000,
        threshold: float = 3.0  # Standard deviations
    ):
        """
        Initialize drift detector.
        
        Args:
            training_stats: Training data statistics (mean, std for each feature)
            window_size: Size of sliding window for production data
            threshold: Number of standard deviations for drift alert
        """
        self.training_stats = training_stats
        self.window_size = window_size
        self.threshold = threshold
        self.window = deque(maxlen=window_size)
        self.feature_names = list(training_stats.keys())
    
    def add_sample(self, features: List[float]):
        """Add a new sample to the window."""
        if len(features) != len(self.feature_names):
            logger.warning(f"Feature count mismatch: expected {len(self.feature_names)}, got {len(features)}")
            return
        
        self.window.append(features)
    
    def detect_drift(self) -> Dict[str, any]:
        """
        Detect drift in current window.
        
        Returns:
            Dictionary with drift detection results
        """
        if len(self.window) < 10:  # Need minimum samples
            return {
                "drift_detected": False,
                "reason": "Insufficient samples",
                "samples": len(self.window)
            }
        
        window_df = pd.DataFrame(list(self.window), columns=self.feature_names)
        drift_results = {}
        drift_detected = False
        
        for feature in self.feature_names:
            if feature not in self.training_stats:
                continue
            
            train_mean = self.training_stats[feature]["mean"]
            train_std = self.training_stats[feature]["std"]
            prod_mean = window_df[feature].mean()
            
            # Calculate z-score
            z_score = abs((prod_mean - train_mean) / train_std) if train_std > 0 else 0
            
            drift_results[feature] = {
                "train_mean": train_mean,
                "prod_mean": prod_mean,
                "z_score": z_score,
                "drift": z_score > self.threshold
            }
            
            if z_score > self.threshold:
                drift_detected = True
        
        return {
            "drift_detected": drift_detected,
            "features": drift_results,
            "samples": len(self.window),
            "threshold": self.threshold
        }
    
    def get_summary_stats(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics of current window."""
        if len(self.window) == 0:
            return {}
        
        window_df = pd.DataFrame(list(self.window), columns=self.feature_names)
        return window_df.describe().to_dict()

