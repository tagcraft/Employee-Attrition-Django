"""
python manage.py train_model

Django-native port of the original project's train.py. Retrains the exact
same 8-feature RandomForestClassifier on the same dataset, and saves the
same bundle shape to model/model.pkl.

Running this (instead of copying over an old model.pkl) is the recommended
fix for any scikit-learn version-compatibility problem: the model is always
trained fresh with whatever scikit-learn is installed in the current
environment, so there is nothing old to unpickle incorrectly.
"""

import sklearn
import joblib
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


FEATURES = [
    "Age", "MonthlyIncome", "JobRole", "OverTime",
    "DistanceFromHome", "JobSatisfaction", "WorkLifeBalance", "TotalWorkingYears",
]
TARGET = "Attrition"
CATEGORICAL_COLS = ["JobRole", "OverTime"]


class Command(BaseCommand):
    help = "Train the Random Forest attrition model and save it to model/model.pkl"

    def handle(self, *args, **options):
        dataset_path = settings.DATASET_PATH

        if not dataset_path.exists():
            raise CommandError(
                f"Dataset not found at {dataset_path}.\n"
                f"Copy WA_Fn-UseC_-HR-Employee-Attrition.csv into the Data/ folder first."
            )

        self.stdout.write(f"Loading dataset from {dataset_path} ...")
        df = pd.read_csv(dataset_path)

        missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing_cols:
            raise CommandError(f"Dataset is missing expected columns: {missing_cols}")

        # Encode target
        df[TARGET] = LabelEncoder().fit_transform(df[TARGET])

        # Encode categorical features
        label_encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

        X = df[FEATURES]
        y = df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.stdout.write("Training RandomForestClassifier ...")
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        self.stdout.write(f"Train accuracy: {train_acc:.4f}  |  Test accuracy: {test_acc:.4f}")

        model_path = settings.MODEL_PATH
        model_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump({
            "model": model,
            "encoders": label_encoders,
            "features": FEATURES,
            "importance": model.feature_importances_,
            "sklearn_version": sklearn.__version__,
        }, model_path)

        self.stdout.write(self.style.SUCCESS(f"✅ Model trained & saved to {model_path}"))
