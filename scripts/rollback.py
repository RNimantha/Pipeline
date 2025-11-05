"""
Model rollback script.
Promotes a previous model version to Production stage in MLflow.
"""
import mlflow
from mlflow.tracking import MlflowClient
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def rollback_model(model_name: str, version: int = None, mlflow_uri: str = "http://localhost:5000"):
    """
    Rollback model to a previous version.
    
    Args:
        model_name: Name of the model in registry
        version: Version to rollback to (None for previous version)
        mlflow_uri: MLflow tracking URI
    """
    try:
        mlflow.set_tracking_uri(mlflow_uri)
        client = MlflowClient(tracking_uri=mlflow_uri)
        
        # Get current production version
        try:
            prod_versions = client.get_latest_versions(model_name, stages=["Production"])
            if prod_versions:
                current_version = prod_versions[0]
                logger.info(f"Current Production version: {current_version.version}")
            else:
                logger.warning("No Production version found")
                current_version = None
        except Exception as e:
            logger.warning(f"Could not get current production version: {e}")
            current_version = None
        
        # If no version specified, get previous version
        if version is None:
            all_versions = client.search_model_versions(f"name='{model_name}'")
            if not all_versions:
                raise ValueError(f"No versions found for model {model_name}")
            
            # Sort by version number
            sorted_versions = sorted(all_versions, key=lambda v: int(v.version), reverse=True)
            
            if current_version:
                # Find previous version
                current_idx = next(
                    (i for i, v in enumerate(sorted_versions) if v.version == current_version.version),
                    None
                )
                if current_idx is not None and current_idx + 1 < len(sorted_versions):
                    version = int(sorted_versions[current_idx + 1].version)
                else:
                    raise ValueError("No previous version found")
            else:
                # Use latest version
                version = int(sorted_versions[0].version)
        
        logger.info(f"Rolling back to version {version}")
        
        # Transition current production to Archived
        if current_version:
            try:
                client.transition_model_version_stage(
                    name=model_name,
                    version=current_version.version,
                    stage="Archived"
                )
                logger.info(f"Archived current Production version {current_version.version}")
            except Exception as e:
                logger.warning(f"Could not archive current version: {e}")
        
        # Promote target version to Production
        client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage="Production"
        )
        
        logger.info(f"Successfully rolled back to version {version}")
        logger.info(f"Model {model_name} version {version} is now in Production stage")
        
        return {
            "status": "success",
            "model_name": model_name,
            "previous_version": current_version.version if current_version else None,
            "new_version": version
        }
    
    except Exception as e:
        logger.error(f"Rollback failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rollback MLflow model to previous version")
    parser.add_argument("--model-name", required=True, help="Model name in registry")
    parser.add_argument("--version", type=int, help="Version to rollback to (default: previous)")
    parser.add_argument("--mlflow-uri", default="http://localhost:5000", help="MLflow tracking URI")
    
    args = parser.parse_args()
    
    try:
        result = rollback_model(args.model_name, args.version, args.mlflow_uri)
        print(f"Rollback successful: {result}")
    except Exception as e:
        print(f"Rollback failed: {e}")
        sys.exit(1)

