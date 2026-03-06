import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def evaluate_model_performance(model, X_test, y_test, model_name="Model"):
    """تقييم أداء النموذج وعرض التقارير والرسوم البيانية"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n--- تقرير التصنيف لـ {model_name} ---")
    print(classification_report(y_test, y_pred))

    print(f"\n--- مصفوفة الارتباك لـ {model_name} ---")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title(f"مصفوفة الارتباك لـ {model_name}")
    plt.ylabel("القيمة الحقيقية")
    plt.xlabel("القيمة المتوقعة")
    plt.savefig(f"telecom_churn_project/reports/{model_name}_confusion_matrix.png")
    plt.show()

    print(f"\n--- منحنى ROC لـ {model_name} ---")
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"منحنى ROC (المساحة = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("معدل الإيجابية الكاذبة (False Positive Rate)")
    plt.ylabel("معدل الإيجابية الحقيقية (True Positive Rate)")
    plt.title(f"منحنى خاصية تشغيل المستقبل (ROC) لـ {model_name}")
    plt.legend(loc="lower right")
    plt.savefig(f"telecom_churn_project/reports/{model_name}_roc_curve.png")
    plt.show()

def plot_feature_importance(model, feature_names, model_name="Model"):
    """رسم أهمية الميزات للنماذج الشجرية"""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.title(f"أهمية الميزات لـ {model_name}")
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.xlabel("الأهمية")
        plt.ylabel("الميزة")
        plt.tight_layout()
        plt.savefig(f"telecom_churn_project/reports/{model_name}_feature_importance.png")
        plt.show()
    else:
        print(f"النموذج {model_name} لا يدعم خاصية أهمية الميزات بشكل مباشر.")
