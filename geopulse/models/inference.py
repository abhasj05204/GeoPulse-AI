"""Load a trained recurrence model and classify its predictions."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from geopulse.models.anomaly import score_anomalies
from geopulse.models.explanations import local_explanation


class RecurrencePredictor:
    def __init__(self, path="artifacts/recurrence_model.joblib"):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact missing: {path}")

        artifact = joblib.load(path)
        self.spatial_metadata = artifact.get("spatial_metadata")
        self.calibration = artifact.get("calibration")
        self.anomaly_detector = artifact.get("anomaly_detector")
        self.explanation_background = artifact.get("explanation_background")
        self.model = artifact["model"]
        self.model_name = artifact["model_name"]
        self.features = artifact["feature_columns"]
        self.decision_threshold = float(artifact.get("decision_threshold", 0.5))
        self.risk_thresholds = artifact.get(
            "risk_thresholds", {"medium": 0.4, "high": 0.7}
        )
        if (not isinstance(self.features, list) or not self.features
                or not all(isinstance(name, str) for name in self.features)
                or len(set(self.features)) != len(self.features)):
            raise ValueError("Invalid model feature contract")
        if not isinstance(self.model_name, str) or not self.model_name:
            raise ValueError("Invalid model name")
        if not callable(getattr(self.model, "predict_proba", None)):
            raise ValueError("Model cannot produce probabilities")
        classes = getattr(self.model, "classes_", None)
        if classes is not None and not np.array_equal(classes, [0, 1]):
            raise ValueError("Model classes must be ordered 0 and 1")
        medium, high = self.risk_thresholds["medium"], self.risk_thresholds["high"]
        if not 0 <= self.decision_threshold <= 1 or not 0 <= medium < high <= 1:
            raise ValueError("Invalid model thresholds")

    def predict(self, rows: list[dict]) -> list[dict]:
        frame = pd.DataFrame(rows)
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")

        matrix = np.asarray(self.model.predict_proba(frame[self.features]), dtype=float)
        if (matrix.shape != (len(frame), 2) or not np.isfinite(matrix).all()
                or np.any((matrix < 0) | (matrix > 1))
                or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)):
            raise ValueError("Invalid model probability output")
        probabilities = matrix[:, 1]
        medium = self.risk_thresholds["medium"]
        high = self.risk_thresholds["high"]
        output = []

        for probability in probabilities:
            if probability >= high:
                level = "High"
            elif probability >= medium:
                level = "Medium"
            else:
                level = "Low"

            output.append(
                {
                    "recurrence_probability": float(probability),
                    "risk_score": round(float(probability) * 100, 2),
                    "risk_level": level,
                    "predicted_recurrence": bool(
                        probability >= self.decision_threshold
                    ),
                    "decision_threshold": self.decision_threshold,
                    "model_name": self.model_name,
                }
            )

        return output


    def anomalies(self, rows: list[dict]) -> list[dict]:
        if self.anomaly_detector is None:
            raise ValueError("Anomaly detector unavailable; retrain the model")
        frame = pd.DataFrame(rows)
        missing = set(self.anomaly_detector["features"]) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing anomaly features: {sorted(missing)}")
        return score_anomalies(self.anomaly_detector, frame)


    def explain(self, row: dict) -> dict:
        if self.explanation_background is None:
            raise ValueError("SHAP reference unavailable; retrain the model")
        frame = pd.DataFrame([row])
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")
        return local_explanation(self.model, self.explanation_background, frame)
