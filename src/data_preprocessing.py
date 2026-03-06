import pandas as pd
import numpy as np

def load_data(file_path):
    """تحميل البيانات من ملف CSV"""
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    """تنظيف البيانات ومعالجة القيم المفقودة"""
    # تحويل TotalCharges إلى أرقام ومعالجة القيم الفارغة
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    
    # إزالة customerID لأنه غير مفيد للنموذج
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)
        
    # تحويل هدف التنبؤ (Churn) إلى أرقام
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
        
    return df

def handle_categorical(df):
    """التعامل مع المتغيرات الفئوية"""
    # تحويل المتغيرات الثنائية (Yes/No) إلى 0/1
    binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: 1 if x == "Yes" else 0)
            
    # تحويل Gender
    if "gender" in df.columns:
        df["gender"] = df["gender"].apply(lambda x: 1 if x == "Female" else 0)
        
    # One-Hot Encoding للمتغيرات الفئوية الأخرى
    categorical_cols = ["MultipleLines", "InternetService", "OnlineSecurity", 
                        "OnlineBackup", "DeviceProtection", "TechSupport", 
                        "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
    
    df = pd.get_dummies(df, columns=[col for col in categorical_cols if col in df.columns])
    
    return df
