# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

# =============================================================================
# PROJECT: HR Analytics - Employee Attrition Prediction
# AUTHOR: Metin Faruk Us
# TOPIC: Predicting Attrition Risk using Machine Learning (CRISP-DM)
# =============================================================================

# --- 1. LOADING LIBRARIES ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier  
from sklearn.metrics import classification_report, confusion_matrix

# Visualization Settings
sns.set(style="whitegrid")
import warnings
warnings.filterwarnings('ignore')

# --- 2. DATA LOADING & PREPARATION ---
data_path = "C:/Users/melis/Desktop/HR-Attrition-Prediction-Project/WA_Fn-UseC_-HR-Employee-Attrition.csv"
df = pd.read_csv(data_path)

# Dropping unnecessary columns
df = df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1)

# Mapping Categorical Data to Numerical
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})

# --- 3. EXPLORATORY DATA ANALYSIS (EDA) & HYPOTHESES ---
# Hypothesis 1: Distance From Home vs Attrition 
plt.figure(figsize=(10, 6))
sns.boxplot(x='Attrition', y='DistanceFromHome', data=df, palette='Set2')
plt.title('Hypothesis 1: Distance From Home vs Attrition')
plt.show()

# Hypothesis 2: Environment Satisfaction 
plt.figure(figsize=(10, 6))
sns.countplot(x='EnvironmentSatisfaction', hue='Attrition', data=df, palette='coolwarm')
plt.title('Hypothesis 2: Office Environment Satisfaction')
plt.show()

# --- 4. FEATURE SELECTION & DATA SPLIT ---
selected_features = [
    'DistanceFromHome', 'EnvironmentSatisfaction',
    'WorkLifeBalance', 'RelationshipSatisfaction',
    'OverTime', 'MonthlyIncome'
]
X = df[selected_features] 
y = df['Attrition'] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =============================================================================
# --- 5. MODEL SELECTION & COMPARISON ---
# =============================================================================

# MODEL 1: Standard Logistic Regression 
print("\n--- MODEL 1: STANDARD LOGISTIC REGRESSION ---")
model_log = LogisticRegression(max_iter=1000)
model_log.fit(X_train, y_train)
pred_log = model_log.predict(X_test)
print(classification_report(y_test, pred_log))

# MODEL 2: DECISION TREE
print("\n--- MODEL 2: DECISION TREE ---")
# class_weight='balanced' so that the model considers the departing employees
model_tree = DecisionTreeClassifier(class_weight='balanced', random_state=42)
model_tree.fit(X_train, y_train)
pred_tree = model_tree.predict(X_test)
print(classification_report(y_test, pred_tree))

# MODEL 3: RANDOM FOREST
print("\n--- MODEL 3: RANDOM FOREST ---")
model_rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model_rf.fit(X_train, y_train)
pred_rf = model_rf.predict(X_test)
print(classification_report(y_test, pred_rf))

# MODEL 4 (FINAL): Balanced Logistic Regression (CHAMPION MODEL) 
# Goal: Increase Recall for the 'Attrition' class
print("\n--- MODEL 4: BALANCED LOGISTIC REGRESSION ---")
final_model = LogisticRegression(class_weight='balanced', solver='liblinear', C=100, max_iter=1000)
final_model.fit(X_train, y_train)
final_pred = final_model.predict(X_test)

print(classification_report(y_test, final_pred)) 

# --- 6. FINAL RESULTS VISUALIZATION ---
cm = confusion_matrix(y_test, final_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Predicted: Stay', 'Predicted: Leave'],
            yticklabels=['Actual: Stay', 'Actual: Leave']) 

plt.title('Final Model Success (Confusion Matrix)') 
plt.show()