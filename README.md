# Disease Diagnosis Prediction System 🩺

A multi-output machine learning model that predicts:
- **Diagnosis**
- **Severity Level**
- **Recommended Treatment Plan**

Based on patient symptoms, age, gender, and blood pressure.

## Features
- Predicts 3 outputs at once using `MultiOutputClassifier`
- Uses Random Forest (robust and interpretable)
- Automatic symptom feature engineering from free-text symptoms
- Saves and reuses trained model

## Dataset Expected Format (`disease_diagnosis.csv`)

| Column                  | Example                |
|-------------------------|------------------------|
| Patient_ID              | 1                      |
| Age                     | 45                     |
| Gender                  | Male / Female          |
| Symptom_1               | Fever                  |
| Symptom_2               | Cough                  |
| Symptom_3               | Fatigue                |
| Blood_Pressure_mmHg     | 120/80                 |
| Heart_Rate_bpm          | 88                     |
| Oxygen_Saturation_%     | 98                     |
| Diagnosis               | Flu                    |
| Severity                | Mild                   |
| Treatment_Plan          | Rest, Hydration        |

## How to Use

### 1. First Time (Train the Model)
```bash
python main.py