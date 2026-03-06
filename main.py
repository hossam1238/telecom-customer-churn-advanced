import pandas as pd
from src.data_preprocessing import load_data, clean_data, handle_categorical
from src.feature_engineering import create_features
from src.model_training import train_and_evaluate_models
from src.evaluation import evaluate_model_performance, plot_feature_importance
import os
import joblib

def main():
    # 1. تحميل البيانات
    print("\n--- تحميل البيانات ---")
    # تأكد من وجود ملف البيانات في المسار الصحيح
    data_path = "/home/ubuntu/telecom_churn_project/data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if not os.path.exists(data_path):
        print(f"خطأ: ملف البيانات غير موجود في {data_path}")
        print("يرجى تنزيل ملف \"WA_Fn-UseC_-Telco-Customer-Churn.csv\" من Kaggle ووضعه في مجلد data.")
        return

    df = load_data(data_path)
    print("تم تحميل البيانات بنجاح.")

    # 2. معالجة البيانات
    print("\n--- معالجة البيانات ---")
    df_cleaned = clean_data(df.copy())
    df_processed = handle_categorical(df_cleaned.copy())
    print("تمت معالجة البيانات بنجاح.")

    # 3. هندسة الميزات
    print("\n--- هندسة الميزات ---")
    df_featured = create_features(df_processed.copy())
    print("تمت هندسة الميزات بنجاح.")

    # فصل الميزات عن المتغير الهدف
    X = df_featured.drop("Churn", axis=1)
    y = df_featured["Churn"]
    feature_names = X.columns.tolist()

    # 4. تدريب وتقييم النماذج
    print("\n--- تدريب وتقييم النماذج ---")
    models_dir = "/home/ubuntu/telecom_churn_project/models"
    os.makedirs(models_dir, exist_ok=True)
    
    results, best_model_name = train_and_evaluate_models(X, y, models_dir)
    print("\nنتائج تقييم النماذج:")
    for name, metrics in results.items():
        print(f"  {name}: {metrics}")

    # 5. تقييم النموذج الأفضل بشكل مفصل
    print(f"\n--- تقييم مفصل للنموذج الأفضل: {best_model_name} ---")
    best_model = joblib.load(f"{models_dir}/{best_model_name.lower()}_model.pkl")
    scaler = joblib.load(f"{models_dir}/scaler.pkl")

    # إعادة تقسيم البيانات للحصول على X_test, y_test متطابقة مع ما تم استخدامه في التدريب
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_scaled = scaler.transform(X_test)

    reports_dir = "/home/ubuntu/telecom_churn_project/reports"
    os.makedirs(reports_dir, exist_ok=True)

    evaluate_model_performance(best_model, X_test_scaled, y_test, model_name=best_model_name)
    plot_feature_importance(best_model, feature_names, model_name=best_model_name)

    print("\nتم الانتهاء من تنفيذ المشروع بنجاح!")

if __name__ == "__main__":
    main()
