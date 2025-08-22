import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE


class FraudDetectionModel:
    def __init__(self, filename):
        self.filename = filename
        # Only Random Forest for now (faster + stable)
        self.models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=50, max_depth=5, random_state=0, class_weight='balanced'
            )
        }
        self.results = {}

    def load_data(self):
        # Load dataset (take only first 10k rows for faster training)
        data = pd.read_csv(self.filename).head(10000)

        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        # Fix SMOTE compatibility for Python 3.7 + imblearn 0.7.0
        smote = SMOTE(random_state=42, sampling_strategy='auto')
        X, y = smote.fit_resample(X, y)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        return len(X), len(self.X_train), len(self.X_test)

    def train_models(self):
        for name, model in self.models.items():
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)

            acc = accuracy_score(self.y_test, y_pred) * 100
            report = classification_report(self.y_test, y_pred, digits=3)
            cm = confusion_matrix(self.y_test, y_pred)
            roc = roc_auc_score(self.y_test, model.predict_proba(self.X_test)[:, 1])

            self.results[name] = {
                "accuracy": acc,
                "classification_report": report,
                "confusion_matrix": cm,
                "roc_auc": roc,
                "model": model
            }
        return self.results

    def predict(self, model_name, X):
        model = self.results[model_name]["model"]
        return model.predict([X])[0]

    def get_feature_importance(self):
        rf_model = self.results["Random Forest"]["model"]
        importances = rf_model.feature_importances_
        return importances
