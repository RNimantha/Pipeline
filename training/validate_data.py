"""
Data validation script for incoming CSV data.
Validates data quality, schema, and basic statistics.
"""
import pandas as pd
import sys
import json
from pathlib import Path
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_data(data_path: str) -> Dict[str, Any]:
    """
    Validate incoming CSV data.
    
    Args:
        data_path: Path to CSV file
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "statistics": {}
    }
    
    try:
        # Read data
        df = pd.read_csv(data_path)
        logger.info(f"Loaded data with shape: {df.shape}")
        
        # Basic validation
        if df.empty:
            validation_results["valid"] = False
            validation_results["errors"].append("Data file is empty")
            return validation_results
        
        # Check for required columns (example: iris dataset)
        required_columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            validation_results["valid"] = False
            validation_results["errors"].append(f"Missing required columns: {missing_columns}")
        
        # Check for null values
        null_counts = df.isnull().sum()
        if null_counts.any():
            validation_results["warnings"].append(f"Null values found: {null_counts[null_counts > 0].to_dict()}")
        
        # Check for duplicates
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            validation_results["warnings"].append(f"Found {duplicate_count} duplicate rows")
        
        # Statistical validation
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            if df[col].min() < 0 and col not in ['petal_length', 'sepal_length', 'petal_width', 'sepal_width']:
                validation_results["warnings"].append(f"Column {col} has negative values")
        
        # Data type validation
        expected_dtypes = {
            "sepal_length": "float64",
            "sepal_width": "float64",
            "petal_length": "float64",
            "petal_width": "float64",
            "species": "object"
        }
        for col, expected_dtype in expected_dtypes.items():
            if col in df.columns:
                if str(df[col].dtype) != expected_dtype:
                    validation_results["warnings"].append(
                        f"Column {col} has dtype {df[col].dtype}, expected {expected_dtype}"
                    )
        
        # Calculate statistics
        validation_results["statistics"] = {
            "rows": len(df),
            "columns": len(df.columns),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
            "numeric_stats": df[numeric_cols].describe().to_dict() if len(numeric_cols) > 0 else {}
        }
        
        logger.info(f"Validation completed. Valid: {validation_results['valid']}")
        
    except Exception as e:
        validation_results["valid"] = False
        validation_results["errors"].append(f"Error during validation: {str(e)}")
        logger.error(f"Validation error: {e}", exc_info=True)
    
    return validation_results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate_data.py <data_path>")
        sys.exit(1)
    
    data_path = sys.argv[1]
    results = validate_data(data_path)
    
    # Save validation results
    output_path = Path(data_path).parent / "validation_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Exit with error code if validation failed
    if not results["valid"]:
        print(f"Validation failed: {results['errors']}")
        sys.exit(1)
    else:
        print(f"Validation passed. Statistics: {results['statistics']}")

