import pandas as pd
import numpy as np

def create_features(df):
    """إنشاء ميزات جديدة من البيانات الموجودة"""
    # مثال: إنشاء ميزة نسبة الرسوم الشهرية إلى إجمالي الرسوم
    df["MonthlyCharges_to_TotalCharges_Ratio"] = df["MonthlyCharges"] / df["TotalCharges"]
    df["MonthlyCharges_to_TotalCharges_Ratio"] = df["MonthlyCharges_to_TotalCharges_Ratio"].replace([np.inf, -np.inf], 0).fillna(0)

    # مثال: إنشاء ميزة لتحديد ما إذا كان العميل لديه خدمات متعددة
    # يجب أن نكون حذرين هنا لأن أسماء الأعمدة تعتمد على الـ One-Hot Encoding من الخطوة السابقة.
    # سنفترض أن الأعمدة موجودة بعد معالجة البيانات الفئوية.
    # هذا الجزء قد يحتاج إلى تعديل بناءً على الأعمدة الفعلية بعد الـ One-Hot Encoding.
    service_cols = [col for col in df.columns if any(s in col for s in ['MultipleLines', 'InternetService', 'OnlineSecurity', 
                                                                      'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                                                                      'StreamingTV', 'StreamingMovies']) and 'No' not in col and 'No phone service' not in col and 'No internet service' not in col]
    
    if service_cols:
        df["HasMultipleServices"] = df[service_cols].sum(axis=1)
        df["HasMultipleServices"] = df["HasMultipleServices"].apply(lambda x: 1 if x > 1 else 0)
    else:
        df["HasMultipleServices"] = 0 # إذا لم يتم العثور على أعمدة الخدمات، افترض عدم وجود خدمات متعددة

    return df
