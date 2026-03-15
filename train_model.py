import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

print('Loading data...')
# This script trains the attrition model for Ramogi Institute
df = pd.read_csv('data/HR-Attrition-Dataset.csv')
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=columns_to_drop)
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})

print('Feature engineering...')
df['AnnualIncome'] = df['MonthlyIncome'] * 12
df['IncomePerYear'] = df['AnnualIncome'] / (df['TotalWorkingYears'] + 1)
df['TenureGroup'] = pd.cut(df['YearsAtCompany'], bins=[0, 2, 5, 10, 40], labels=['Early', 'Mid', 'Senior', 'Veteran'])
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 55, 100], labels=['Young', 'Early-Career', 'Mid-Career', 'Late-Career', 'Senior'])

print('Encoding categorical variables...')
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

print('Splitting data...')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print('Training model...')
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print('Saving model...')
joblib.dump(model, 'model/attrition_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

print('Saving cleaned data...')
df_encoded.to_csv('data/hr_dataset_cleaned.csv', index=False)

# Generate risk scores
print('Generating risk scores...')
risk_probabilities = model.predict_proba(df_encoded.drop('Attrition', axis=1))[:, 1]
df['Attrition_Risk'] = risk_probabilities
df['Risk_Level'] = pd.cut(df['Attrition_Risk'], bins=[0, 0.3, 0.6, 1.0], labels=['Low', 'Medium', 'High'])

# Save high-risk employees
display_cols = ['Age', 'Department', 'JobRole', 'MonthlyIncome', 'YearsAtCompany', 'OverTime', 'JobSatisfaction', 'Attrition_Risk', 'Risk_Level']
high_risk = df[df['Risk_Level'] == 'High'].sort_values('Attrition_Risk', ascending=False)
high_risk[display_cols].to_csv('reports/high_risk_employees.csv', index=False)

print('Done!')
print(f'Model accuracy: {model.score(X_test, y_test):.4f}')
print(f'Total employees: {len(df)}')
print(f'High risk: {(df["Risk_Level"]=="High").sum()}')
print(f'Medium risk: {(df["Risk_Level"]=="Medium").sum()}')
print(f'Low risk: {(df["Risk_Level"]=="Low").sum()}')
