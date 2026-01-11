# -*- coding: utf-8 -*-
"""
Created on Sun Jan 11 04:09:35 2026

"""

# 📊 HR Analytics: Employee Attrition Prediction

This project focuses on predicting employee attrition risk by integrating **5 years of operational field experience** with **Data Science** methodologies. The primary goal is to provide actionable business insights rather than just achieving high technical scores.

## 👤 About the Author
**Metin Faruk Us**
* Graduate of Dokuz Eylül University - Public Administration.
* 5 years of experience in high-pressure Call Center operations.
* Transitioning domain expertise into Data-Driven decision making.

## 🔍 Context & Problem Statement
In my professional experience, I observed that employee turnover (attrition) is rarely about salary alone. This project uses the **IBM HR Analytics dataset** to prove that human-centric factors are the real drivers of resignation.

## 💡 Core Hypotheses
Based on field observations, this analysis tests four key factors:
1. **The Commute Factor:** Long travel times decrease employee resilience.
2. **Physical Environment:** Office ergonomics and satisfaction directly impact loyalty.
3. **Work-Life Balance:** Excessive overtime is a primary driver of burnout.
4. **Social Fabric:** A lack of workplace relationships accelerates the decision to leave.

## 🛠️ Technical Stack & Methodology
* **Methodology:** CRISP-DM.
* **Languages & Libraries:** Python (Pandas, Matplotlib, Seaborn, Scikit-Learn).
* **AI Collaboration:** Gemini Advanced and NotebookLM were utilized as research and coding assistants.

## 📈 Key Achievement: "Strategic Recall"
The most critical part of this project was the shift from "Accuracy" to "Business Value":
* **The Challenge:** Initial models (Logistic Regression & Random Forest) had high accuracy (~87%) but failed to detect leaving employees (Recall was only 5%).
* **The Solution:** By implementing **Class Weighting (`class_weight='balanced'`)**, the model was taught that missing a resignation is more costly than a false alarm.
* **Result:** Successfully increased the **Recall (Detection Rate)** from **5% to 51%**.

## 🚀 Business Recommendations
Based on the data-driven findings, the organization should:
* Expand shuttle services to mitigate commute fatigue.
* Enhance office ergonomics to boost environmental satisfaction.
* Implement social engagement activities to strengthen workplace bonds.