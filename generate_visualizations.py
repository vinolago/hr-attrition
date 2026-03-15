import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print('Loading data...')
# Load and prepare data
df = pd.read_csv('data/HR-Attrition-Dataset.csv')

# Encode target variable
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})

print('Generating visualizations...')

# 1. Attrition Distribution
fig, ax = plt.subplots(figsize=(8, 5))
attrition_counts = df['Attrition'].value_counts()
colors = ['#2ecc71', '#e74c3c']
bars = ax.bar(['No (0)', 'Yes (1)'], attrition_counts.values, color=colors, edgecolor='black', linewidth=1.2)
ax.set_xlabel('Attrition', fontsize=12)
ax.set_ylabel('Count', fontsize=12)
ax.set_title('Employee Attrition Distribution', fontsize=14, fontweight='bold')
for bar, count in zip(bars, attrition_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
            f'{count}\n({count/len(df)*100:.1f}%)', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/01_attrition_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('1. Attrition distribution saved')

# 2. Attrition by Department
fig, ax = plt.subplots(figsize=(10, 6))
dept_attrition = df.groupby('Department')['Attrition'].mean().sort_values(ascending=False)
colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = ax.bar(dept_attrition.index, dept_attrition.values * 100, color=colors, edgecolor='black', linewidth=1.2)
ax.set_xlabel('Department', fontsize=12)
ax.set_ylabel('Attrition Rate (%)', fontsize=12)
ax.set_title('Attrition Rate by Department', fontsize=14, fontweight='bold')
ax.set_ylim(0, 25)
for bar, val in zip(bars, dept_attrition.values * 100):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/02_attrition_by_department.png', dpi=150, bbox_inches='tight')
plt.close()
print('2. Attrition by department saved')

# 3. Attrition by Overtime
fig, ax = plt.subplots(figsize=(8, 6))
overtime_attrition = df.groupby('OverTime')['Attrition'].mean() * 100
colors = ['#2ecc71', '#e74c3c']
bars = ax.bar(['No Overtime', 'Overtime'], overtime_attrition.values, color=colors, edgecolor='black', linewidth=1.2)
ax.set_xlabel('Overtime', fontsize=12)
ax.set_ylabel('Attrition Rate (%)', fontsize=12)
ax.set_title('Attrition Rate by Overtime Status', fontsize=14, fontweight='bold')
ax.set_ylim(0, 35)
for bar, val in zip(bars, overtime_attrition.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/03_attrition_by_overtime.png', dpi=150, bbox_inches='tight')
plt.close()
print('3. Attrition by overtime saved')

# 4. Monthly Income vs Attrition
fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, ax=ax, palette=['#2ecc71', '#e74c3c'])
ax.set_xlabel('Attrition', fontsize=12)
ax.set_ylabel('Monthly Income ($)', fontsize=12)
ax.set_title('Monthly Income Distribution by Attrition Status', fontsize=14, fontweight='bold')
ax.set_xticklabels(['No', 'Yes'])
plt.tight_layout()
plt.savefig('reports/04_income_vs_attrition.png', dpi=150, bbox_inches='tight')
plt.close()
print('4. Income vs attrition saved')

# 5. Tenure Analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist([df[df['Attrition']==0]['YearsAtCompany'], df[df['Attrition']==1]['YearsAtCompany']], 
             bins=20, label=['Stayers', 'Leavers'], color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Years at Company', fontsize=11)
axes[0].set_ylabel('Count', fontsize=11)
axes[0].set_title('Years at Company Distribution', fontsize=12, fontweight='bold')
axes[0].legend()
df['TenureGroup'] = pd.cut(df['YearsAtCompany'], bins=[0, 2, 5, 10, 40], 
                          labels=['0-2 years', '3-5 years', '6-10 years', '10+ years'])
tenure_attrition = df.groupby('TenureGroup')['Attrition'].mean() * 100
axes[1].bar(tenure_attrition.index.astype(str), tenure_attrition.values, color='#e74c3c', edgecolor='black')
axes[1].set_xlabel('Tenure Group', fontsize=11)
axes[1].set_ylabel('Attrition Rate (%)', fontsize=11)
axes[1].set_title('Attrition Rate by Tenure Group', fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 25)
plt.tight_layout()
plt.savefig('reports/05_tenure_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print('5. Tenure analysis saved')

# 6. Attrition by Job Role
fig, ax = plt.subplots(figsize=(12, 8))
role_attrition = df.groupby('JobRole')['Attrition'].mean().sort_values(ascending=False) * 100
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(role_attrition)))
bars = ax.barh(role_attrition.index, role_attrition.values, color=colors, edgecolor='black')
ax.set_xlabel('Attrition Rate (%)', fontsize=12)
ax.set_ylabel('Job Role', fontsize=12)
ax.set_title('Attrition Rate by Job Role', fontsize=14, fontweight='bold')
ax.set_xlim(0, 45)
plt.tight_layout()
plt.savefig('reports/06_attrition_by_job_role.png', dpi=150, bbox_inches='tight')
plt.close()
print('6. Attrition by job role saved')

# 7. Age Analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist([df[df['Attrition']==0]['Age'], df[df['Attrition']==1]['Age']], 
             bins=20, label=['Stayers', 'Leavers'], color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Age', fontsize=11)
axes[0].set_ylabel('Count', fontsize=11)
axes[0].set_title('Age Distribution', fontsize=12, fontweight='bold')
axes[0].legend()
df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 55, 100], 
                        labels=['<25', '25-35', '35-45', '45-55', '55+'])
age_attrition = df.groupby('AgeGroup')['Attrition'].mean() * 100
axes[1].bar(age_attrition.index.astype(str), age_attrition.values, color='#e74c3c', edgecolor='black')
axes[1].set_xlabel('Age Group', fontsize=11)
axes[1].set_ylabel('Attrition Rate (%)', fontsize=11)
axes[1].set_title('Attrition Rate by Age Group', fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 30)
plt.tight_layout()
plt.savefig('reports/07_age_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print('7. Age analysis saved')

# 8. Job Satisfaction
fig, ax = plt.subplots(figsize=(8, 6))
satisfaction_attrition = df.groupby('JobSatisfaction')['Attrition'].mean() * 100
colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
bars = ax.bar(['Low', 'Medium', 'High', 'Very High'], satisfaction_attrition.values, 
              color=colors, edgecolor='black', linewidth=1.2)
ax.set_xlabel('Job Satisfaction Level', fontsize=12)
ax.set_ylabel('Attrition Rate (%)', fontsize=12)
ax.set_title('Attrition Rate by Job Satisfaction', fontsize=14, fontweight='bold')
ax.set_ylim(0, 25)
for bar, val in zip(bars, satisfaction_attrition.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/08_job_satisfaction.png', dpi=150, bbox_inches='tight')
plt.close()
print('8. Job satisfaction saved')

# 9. Correlation Matrix
fig, ax = plt.subplots(figsize=(12, 10))
numeric_cols = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'TotalWorkingYears', 
                'JobSatisfaction', 'OverTime', 'DistanceFromHome', 'Attrition']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, fmt='.2f',
            square=True, linewidths=0.5, ax=ax)
ax.set_title('Correlation Matrix of Key Variables', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/09_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print('9. Correlation matrix saved')

# 10. Business Travel
fig, ax = plt.subplots(figsize=(8, 6))
travel_attrition = df.groupby('BusinessTravel')['Attrition'].mean().sort_values(ascending=False) * 100
colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = ax.bar(travel_attrition.index, travel_attrition.values, color=colors, edgecolor='black', linewidth=1.2)
ax.set_xlabel('Business Travel Frequency', fontsize=12)
ax.set_ylabel('Attrition Rate (%)', fontsize=12)
ax.set_title('Attrition Rate by Business Travel', fontsize=14, fontweight='bold')
ax.set_ylim(0, 20)
for bar, val in zip(bars, travel_attrition.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/10_business_travel.png', dpi=150, bbox_inches='tight')
plt.close()
print('10. Business travel saved')

print('\n✅ All visualizations generated successfully!')
print('    Saved to: reports/')
