"""
Loads the trained model bundle (model.pkl) once and exposes a simple
predict_attrition() function for the views to call.

model.pkl is expected to be a dict of the form:
    {
        "model": <fitted RandomForestClassifier>,
        "encoders": {"JobRole": LabelEncoder(...), "OverTime": LabelEncoder(...)},
        "features": [list of 8 feature names, in training order],
        "importance": <array of feature_importances_>,
        "sklearn_version": "1.4.2",   # added by train_model command, optional
    }

--- Why version compatibility matters ---
scikit-learn pickles are NOT guaranteed to be forward/backward compatible
across versions. A model.pkl trained with an old scikit-learn (e.g. the
version used for the original Flask project) can fail to unpickle, or
worse, unpickle "successfully" but behave incorrectly, on a different
scikit-learn version.

This module:
  1. Tries to load model.pkl normally.
  2. If loading fails, raises a clear, actionable ModelLoadError instead of
     letting a cryptic traceback bubble up to the user.
  3. If loading succeeds but the scikit-learn version used to train the
     model doesn't match the currently installed version, it logs a
     warning (via Django's logging) rather than silently risking a subtle
     mismatch.
  4. The safest fix in all failure cases is the same: regenerate model.pkl
     with the currently installed scikit-learn by running
         python manage.py train_model
     which re-runs the exact training logic from the original project
     against the CSV dataset. This sidesteps pickle compatibility issues
     entirely, since nothing old is ever unpickled.
"""

import logging
import warnings

import joblib
import sklearn
from django.conf import settings

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when model.pkl is missing, unreadable, or malformed."""
    pass


_bundle = None  # module-level cache so we only load once per process


def _load_bundle():
    global _bundle
    if _bundle is not None:
        return _bundle

    model_path = settings.MODEL_PATH

    if not model_path.exists():
        raise ModelLoadError(
            f"No model file found at {model_path}.\n"
            f"Run:  python manage.py train_model\n"
            f"(make sure the dataset CSV is in the Data/ folder first)."
        )

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(model_path)

        for w in caught:
            # scikit-learn raises InconsistentVersionWarning (or similar)
            # when unpickling a model trained on a different sklearn version.
            logger.warning("Warning while loading model.pkl: %s", w.message)

    except ModuleNotFoundError as e:
        # Happens when the pickle references an internal sklearn module path
        # that moved/was renamed between major versions.
        raise ModelLoadError(
            "model.pkl could not be loaded because it references internals "
            f"from a different scikit-learn version ({e}).\n"
            "Fix: delete model/model.pkl and regenerate it with your "
            "currently installed scikit-learn by running:\n"
            "    python manage.py train_model"
        ) from e

    except Exception as e:
        raise ModelLoadError(
            f"model.pkl exists but could not be loaded ({type(e).__name__}: {e}).\n"
            "Fix: delete model/model.pkl and regenerate it with:\n"
            "    python manage.py train_model"
        ) from e

    # Validate expected shape of the bundle
    required_keys = {"model", "encoders", "features", "importance"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ModelLoadError(
            f"model.pkl doesn't have the expected structure (needs keys: "
            f"{sorted(required_keys)}). Regenerate it with: python manage.py train_model"
        )

    trained_version = bundle.get("sklearn_version")
    current_version = sklearn.__version__
    if trained_version and trained_version != current_version:
        logger.warning(
            "model.pkl was trained with scikit-learn %s but this environment "
            "has %s installed. Predictions may still work, but if you see "
            "errors or unexpected results, regenerate the model with: "
            "python manage.py train_model",
            trained_version, current_version,
        )

    _bundle = bundle
    return _bundle


def predict_attrition(employee_data: dict):
    """
    employee_data: dict with keys Age, MonthlyIncome, JobRole, OverTime,
    DistanceFromHome, JobSatisfaction, WorkLifeBalance, TotalWorkingYears.

    Returns a dict with: prediction (0/1), probability (float 0-100),
    feature_importance (list of {feature, importance}), and the ordered
    `features` list used by the model.
    """
    import pandas as pd

    bundle = _load_bundle()
    model = bundle["model"]
    encoders = bundle["encoders"]
    features = bundle["features"]
    importance = bundle["importance"]

    df = pd.DataFrame([employee_data])

    # Encode categorical columns exactly as done during training
    for col, le in encoders.items():
        if employee_data.get(col) not in le.classes_:
            raise ValueError(
                f"'{employee_data.get(col)}' is not a recognized value for {col}. "
                f"Expected one of: {list(le.classes_)}"
            )
        df[col] = le.transform(df[col])

    df = df[features]

    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1]) * 100

    feature_importance = [
        {"feature": f, "importance": round(float(im), 4)}
        for f, im in zip(features, importance)
    ]

    return {
        "prediction": pred,
        "probability": round(proba, 2),
        "feature_importance": feature_importance,
    }


def get_job_role_choices():
    """Returns the valid JobRole values known to the encoder, for the form dropdown."""
    bundle = _load_bundle()
    le = bundle["encoders"].get("JobRole")
    return list(le.classes_) if le is not None else []
