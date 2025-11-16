import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
import os
import joblib


MODEL_FILE = 'disease_model.pkl'
COLUMN_FILE = 'features_columns.pkl'


def preprocess_data(df):
    
    df = df.copy()
    

    symptom_list = [
        'Fatigue', 'Cough', 'Fever', 'Sore throat',
        'Runny nose', 'Shortness of breath', 'Headache', 'Body ache'
    ]
    for symptom in symptom_list:
        df[symptom] = df[['Symptom_1','Symptom_2','Symptom_3']].apply(lambda x: 1 if symptom in x.values else 0, axis=1)

    df = df.drop(['Symptom_1', 'Symptom_2', 'Symptom_3'], axis=1)
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
    df[['systolic', 'diastolic']] = df['Blood_Pressure_mmHg'].str.split('/', expand=True).astype(int)
    df = df.drop('Blood_Pressure_mmHg', axis=1)
    return df


if not os.path.exists(MODEL_FILE):
# Load dataset
    df = pd.read_csv('disease_diagnosis.csv')
    new_df = df.drop(['Patient_ID','Heart_Rate_bpm','Oxygen_Saturation_%'],axis=1)
    disease_features = new_df.drop(['Diagnosis','Severity','Treatment_Plan'],axis=1)
    disease_labels = new_df[['Diagnosis','Severity','Treatment_Plan']]

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        disease_features, disease_labels, test_size=0.2, random_state=42)


    X_train_processed = preprocess_data(X_train)
    X_test_processed = preprocess_data(X_test)

    rfc = RandomForestClassifier()
    model = MultiOutputClassifier(rfc)
    model.fit(X_train_processed,y_train)

    # Save the trained model
    import joblib
    joblib.dump(model, MODEL_FILE)
    joblib.dump(X_train_processed.columns.tolist(), COLUMN_FILE)
    print("Model saved")

else:
    print("Model already exists.")
    model = joblib.load(MODEL_FILE)
    feature_columns = joblib.load(COLUMN_FILE)
    input_data = pd.read_csv('input.csv')

    input_data_processed = preprocess_data(input_data)
    input_data_processed = input_data_processed[feature_columns]
    predictions = model.predict(input_data_processed)
    result = input_data.copy()
    result[['Diagnosis','Severity','Treatment_Plan']] = predictions
    result.to_csv('predictions.csv', index=False)
    print("Predictions saved to predictions.csv.") 