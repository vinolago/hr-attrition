import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')

print('Loading model and data...')
model = joblib.load('model/attrition_model.pkl')

# Reload and prepare data
df = pd.read_csv('data/HR-Attrition-Dataset.csv')
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=columns_to_drop)
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})
df['AnnualIncome'] = df['MonthlyIncome'] * 12
df['IncomePerYear'] = df['AnnualIncome'] / (df['TotalWorkingYears'] + 1)
df['TenureGroup'] = pd.cut(df['YearsAtCompany'], bins=[0, 2, 5, 10, 40], labels=['Early', 'Mid', 'Senior', 'Veteran'])
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 55, 100], labels=['Young', 'Early-Career', 'Mid-Career', 'Late-Career', 'Senior'])
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('Attrition', axis=1)

# Generate risk scores
risk_probabilities = model.predict_proba(X)[:, 1]
df['Attrition_Risk'] = risk_probabilities
df['Risk_Level'] = pd.cut(df['Attrition_Risk'], bins=[0, 0.3, 0.6, 1.0], labels=['Low', 'Medium', 'High'])

print('Generating model visualizations...')

# 11. Feature Importance
feature_importance = pd.Series(model.feature_importances_, index=X.columns)
feature_importance_sorted = feature_importance.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 8))
top_features = feature_importance_sorted.head(15)
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))
top_features.sort_values().plot(kind='barh', ax=ax, color=colors, edgecolor='black')
ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_ylabel('Features', fontsize=12)
ax.set_title('Top 15 Attrition Drivers', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/12_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print('11. Feature importance saved')

# 12. Risk Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df['Attrition_Risk'], bins=30, color='#e74c3c', edgecolor='black', alpha=0.7)
axes[0].axvline(x=0.3, color='green', linestyle='--', label='Low Risk Threshold (0.3)')
axes[0].axvline(x=0.6, color='orange', linestyle='--', label='Medium Risk Threshold (0.6)')
axes[0].set_xlabel('Attrition Risk Score', fontsize=11)
axes[0].set_ylabel('Count', fontsize=11)
axes[0].set_title('Distribution of Attrition Risk Scores', fontsize=12, fontweight='bold')
axes[0].legend()
risk_counts = df['Risk_Level'].value_counts()
colors = ['#2ecc71', '#f39c12', '#e74c3c']
axes[1].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', 
           colors=colors, explode=[0.02, 0.02, 0.05], startangle=90)
axes[1].set_title('Employee Risk Level Distribution', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/13_risk_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('12. Risk distribution saved')

# 13. High Risk by Department
fig, ax = plt.subplots(figsize=(10, 6))
high_risk_by_dept = df[df['Risk_Level'] == 'High'].groupby('Department').size()
total_by_dept = df.groupby('Department').size()
high_risk_pct = (high_risk_by_dept / total_by_dept * 100).sort_values(ascending=False)
colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = ax.bar(high_risk_pct.index, high_risk_pct.values, color=colors, edgecolor='black')
ax.set_xlabel('Department', fontsize=12)
ax.set_ylabel('High Risk Employee %', fontsize=12)
ax.set_title('High Risk Employees by Department', fontsize=14, fontweight='bold')
for bar, val in zip(bars, high_risk_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/14_high_risk_by_department.png', dpi=150, bbox_inches='tight')
plt.close()
print('13. High risk by department saved')

# 14. Model Evaluation (Confusion Matrix and ROC)
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, df_encoded['Attrition'], test_size=0.2, random_state=42)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Stay', 'Leave'], yticklabels=['Stay', 'Leave'])
axes[0].set_xlabel('Predicted', fontsize=12)
axes[0].set_ylabel('Actual', fontsize=12)
axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color='#e74c3c', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate', fontsize=12)
axes[1].set_ylabel('True Positive Rate', fontsize=12)
axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[1].legend(loc='lower right')
plt.tight_layout()
plt.savefig('reports/11_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print('14. Model evaluation saved')

print('\nAll model visualizations generated successfully!')
