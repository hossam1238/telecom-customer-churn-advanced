import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import joblib

def train_and_evaluate_models(X, y, models_path):
    """تدريب وتقييم نماذج تعلم الآلة المختلفة وحفظها"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # تحجيم الميزات
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, f"{models_path}/scaler.pkl")

    models = {
        "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='''logloss'''),
        "LightGBM": LGBMClassifier(random_state=42),
        "CatBoost": CatBoostClassifier(random_state=42, verbose=0)
    }

    results = {}
    for name, model in models.items():
        print(f"--- Training and Evaluating {name} ---")
        model.fit(X_train_scaled, y_train)
        
        # التقييم
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc
        }
        print(f"Results for {name}: {results[name]}")

        # حفظ النموذج
        joblib.dump(model, f"{models_path}/{name.lower()}_model.pkl")
        print(f"{name} model saved.")

    # تحديد أفضل نموذج بناءً على ROC-AUC
    best_model_name = max(results, key=lambda name: results[name]['ROC-AUC'])
    print(f"\nBest model is: {best_model_name} with ROC-AUC: {results[best_model_name]['ROC-AUC']}")
    
    return results, best_model_name
