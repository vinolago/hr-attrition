# HR Attrition Prediction Project

## Ramogi Institute

### Predicting Employee Attrition Using Data Analytics and Machine Learning

---

## 📋 Project Overview

This project builds a machine learning solution to predict employee attrition for Ramogi Institute. Using the IBM HR Analytics Employee Attrition dataset, we analyze key factors driving employee turnover and develop a predictive model to identify high-risk employees, enabling proactive retention strategies.

---

## 🎯 Business Problem

HR leadership needs to understand:
- **What drives employees to leave?**
- **Which employees are at high risk of leaving?**
- **How can we intervene early to retain talent?**

---

## 📁 Project Structure

```
hr-attrition-prediction/
│
├── data/
│   ├── HR-Attrition-Dataset.csv        # Original IBM dataset
│   └── hr_dataset_cleaned.csv           # Cleaned & engineered dataset
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb           # Data preprocessing & cleaning
│   ├── 02_exploratory_analysis.ipynb    # EDA & visualizations
│   └── 03_modelling.ipynb               # ML modeling & evaluation
│
├── model/
│   ├── attrition_model.pkl              # Trained Random Forest model
│   └── scaler.pkl                       # Feature scaler
│
├── reports/
│   ├── 01_attrition_distribution.png
│   ├── 02_attrition_by_department.png
│   ├── 03_attrition_by_overtime.png
│   ├── 04_income_vs_attrition.png
│   ├── 05_tenure_analysis.png
│   ├── 06_attrition_by_job_role.png
│   ├── 07_age_analysis.png
│   ├── 08_job_satisfaction.png
│   ├── 09_correlation_matrix.png
│   ├── 10_business_travel.png
│   ├── 11_model_evaluation.png
│   ├── 12_feature_importance.png
│   ├── 13_risk_distribution.png
│   ├── 14_high_risk_by_department.png
│   ├── high_risk_employees.csv          # List of high-risk employees
│   └── workforce_insights.pdf          # Business insights report
│
└── README.md
```

---

## 📊 Key Findings

### 1. Overall Attrition
- **Attrition Rate:** 16.14% (237 employees left out of 1,470)
- **Stayers:** 1,233 employees (83.86%)
- **Leavers:** 237 employees (16.14%)

### 2. Top Attrition Drivers (Feature Importance)

| Rank | Factor | Impact |
|------|--------|--------|
| 1 | **OverTime** | Employees working overtime are 2.8x more likely to leave |
| 2 | **MonthlyIncome** | Lower income strongly correlates with higher attrition |
| 3 | **YearsAtCompany** | New employees (<2 years) have highest turnover risk |
| 4 | **JobRole** | Sales Representatives have the highest attrition rate |
| 5 | **Age** | Younger employees (<30) show higher turnover |
| 6 | **JobSatisfaction** | Low satisfaction correlates with departure |
| 7 | **DistanceFromHome** | Longer commutes increase attrition risk |
| 8 | **TotalWorkingYears** | Less experience correlates with higher turnover |

### 3. Department Analysis

| Department | Attrition Rate |
|------------|----------------|
| Sales | 20.63% |
| Human Resources | 14.29% |
| Research & Development | 13.84% |

### 4. Risk Distribution

- **High Risk:** 147 employees (10%)
- **Medium Risk:** 285 employees (19.4%)
- **Low Risk:** 1,038 employees (70.6%)

---

## 🤖 Machine Learning Model

### Model Selection
We evaluated three machine learning algorithms:

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 88.10% | 75.00% | 43.75% | 55.56% |
| **Random Forest** | **86.39%** | **69.70%** | **50.00%** | **58.18%** |
| Gradient Boosting | 85.37% | 63.64% | 45.83% | 53.06% |

### Final Model: Random Forest Classifier
- **Accuracy:** 86.39%
- **ROC-AUC Score:** 0.82
- **Key Strength:** Best balance between precision and recall for identifying leavers

---

## 💡 Business Recommendations

### Immediate Actions

1. **Reduce Overtime Load**
   - Employees with overtime are 2.8x more likely to leave
   - Implement workload management policies
   - Consider hiring additional staff in high-overtime departments

2. **Focus on Early Tenure Employees**
   - Employees with <2 years tenure have the highest attrition
   - Improve onboarding and mentorship programs
   - Create clear career progression paths

3. **Review Compensation**
   - Sales Representatives and Laboratory Technicians show high turnover
   - Conduct salary benchmarking for high-risk roles
   - Consider performance-based bonuses

### Long-term Strategies

4. **Targeted Retention Programs**
   - Create specific programs for high-risk departments (Sales)
   - Implement flexible work arrangements
   - Develop employee wellness programs

5. **Job Satisfaction Initiatives**
   - Regular pulse surveys to monitor satisfaction
   - Address concerns for high-risk employees
   - Create growth opportunities

6. **Predictive Monitoring**
   - Use the risk scoring system to identify at-risk employees
   - Schedule quarterly reviews for high-risk individuals
   - Develop early intervention protocols

---

## 🚀 How to Run the Project

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Running the Notebooks

1. **Data Cleaning:**
   ```bash
   jupyter notebook notebooks/01_data_cleaning.ipynb
   ```

2. **Exploratory Analysis:**
   ```bash
   jupyter notebook notebooks/02_exploratory_analysis.ipynb
   ```

3. **Modeling:**
   ```bash
   jupyter notebook notebooks/03_modelling.ipynb
   ```

### Loading the Model

```python
import joblib
import pandas as pd

# Load the model
model = joblib.load('model/attrition_model.pkl')

# Example: Predict risk for new employee
# Prepare features and use model.predict_proba() to get risk score
```

---

## 📈 Visualizations Included

1. Attrition Distribution
2. Attrition by Department
3. Attrition by Overtime Status
4. Income vs Attrition
5. Tenure Analysis
6. Attrition by Job Role
7. Age Analysis
8. Job Satisfaction Impact
9. Correlation Matrix
10. Business Travel Impact
11. Model Evaluation (Confusion Matrix & ROC Curve)
12. Feature Importance
13. Risk Distribution
14. High-Risk Employees by Department

---

## 📝 Dataset Description

The IBM HR Analytics Employee Attrition dataset contains 35 features:

- **Demographics:** Age, Gender, Marital Status, Distance From Home
- **Job Details:** Department, Job Role, Job Level, Monthly Income
- **Work History:** Years at Company, Total Working Years, Number of Companies Worked
- **Satisfaction:** Job Satisfaction, Environment Satisfaction, Relationship Satisfaction
- **Work-Life:** Overtime, Business Travel, Work-Life Balance
- **Performance:** Performance Rating, Percent Salary Hike, Training Times

---

## 🔒 Model Limitations

1. **Class Imbalance:** The dataset has imbalanced classes (~16% attrition)
2. **Historical Data:** Model predictions are based on historical patterns
3. **External Factors:** Model doesn't account for external economic factors
4. **Bias:** Model may reflect historical biases in the organization

---

## 📅 Project Timeline

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Data Cleaning & Preprocessing | ✅ Complete |
| 2 | Exploratory Data Analysis | ✅ Complete |
| 3 | Feature Engineering | ✅ Complete |
| 4 | Model Training & Evaluation | ✅ Complete |
| 5 | Risk Scoring & Insights | ✅ Complete |
| 6 | Report Generation | ✅ Complete |

---

## 👥 Project Team

- **Senior Data Analyst:** Your AI Assistant
- **Stakeholders:** HR Leadership, Ramogi Institute

---

## 📄 License

This project is for educational and demonstration purposes using the IBM HR Analytics Employee Attrition dataset.

---

## 🔗 References

- IBM HR Analytics Employee Attrition Dataset
- Scikit-learn Documentation
- Seaborn Visualization Library

---

**Built with ❤️ for Ramogi Institute**

*Last Updated: March 2026*
