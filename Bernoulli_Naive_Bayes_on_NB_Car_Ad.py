# -*- coding: utf-8 -*-
"""
Created on Sun Jul 27 16:39:23 2025

@author: vishal
"""

import pandas as pd

# Load the Data Set
df = pd.read_csv("NB_Car_Ad.csv")
df.head()

# =============================================================================
# Business Problem
# =============================================================================
# Business Objective ?
"""
Finding who will buy the SUV

"""

# Business Constraints
"""

"""

# =============================================================================
# Data Dictionary
# =============================================================================

# User ID (Irrelavent)
"""
Type : Quanlitative, Nominal
Description : It shows the user id of the customer
Relevance : Irrelevant, it is irrelevant cause it not describe any information
            about customer should buy car of not
"""

# Gender (Relevent)
"""
Type : Qualitative, Ordinal
Desription : It descibes the gender of customer
Relevance : Relevant, it could relevant to buying the car
"""

# Age (Relevent)
"""
Type : Quantitative, Descrete
Description : It shows the age od the customer
Relevance : Relevant, it is relevant about buying the car
"""

# EstimatedSalary (Relevent)
"""
Type : Quantitative, Descrete
Description : It is Salary of the Customer who buy car
Relevance : Relevant, it is truely relevant about buying the car
"""

# Purchased (Relevent)
"""
Type : Qualitative, Nominal
Description : It shows the customer bought car (1) or not (0)
Relevance : It is target column of the Dataset
"""

# Dropping irrelevant columns
df = df.drop('User ID', axis = 1)

# =============================================================================
# 3. Data Cleaning
# =============================================================================
# Filling null values
df.isna().sum()
# Gender             0
# Age                0
# EstimatedSalary    0
# Purchased          0
# There are zero null values in the dataset

# Duplicated Values
df.duplicated().sum()
"""Ther eare total 20 duplicate values in the dataset"""
df = df.drop_duplicates()
df.duplicated().sum() 
"""Now there are 0 duplicate values in the dataset"""


# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

# Gender
sns.countplot(df, x = 'Gender')
"""Nearly equal count of gender"""

# Age
sns.countplot(df, x = 'Age')
"""Most customer have age 35 and other are moderated"""
sns.displot(df.Age, kde=True)
plt.boxplot(df.Age)
"""There is no outliers and data is normalyy distributed"""

# EstimatedSalary
sns.histplot(df, x = 'EstimatedSalary')
"""There more most frequent customer with 70k to 80k"""
sns.displot(df.EstimatedSalary, kde=True)
plt.boxplot(df.EstimatedSalary)
"""Data has not outliers but it is right skewed"""

# Purchased
sns.countplot(df, x = 'Purchased')
"""
Almost 250 customer not buy cars and
150 customer buy car
"""

# Gender & Purchased
sns.countplot(df, x = 'Gender', hue='Purchased')
"""
There are almost equal number of customer male and female
about 120 which not buy cars
in otherhand there are also nearly equal customer male and female 
about 75 to 70 which buy car
"""

# Age & EstimatedSalary
plt.scatter(x = df.Age, y = df.EstimatedSalary)
"""
Age and EstimatedSalry has no correlation between them
it has low biased and high variance, but it is not linearlly correlated
"""

# =============================================================================
# Data Preperation
# =============================================================================
# Encoding
from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

df.Gender = lb.fit_transform(df.Gender)
df.Gender

# Remove Skewness
import numpy as np
df.EstimatedSalary = np.log(df.EstimatedSalary)

# Normalization
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

norm_df = df.apply(normalization)

# Find variance
import numpy as np

np.var(norm_df)
# Gender             0.249557
# Age                0.063439
# EstimatedSalary    0.059498
# Purchased          0.232687
'''All the column have variance grater than 0.05
Which is good
'''
# =============================================================================
# Splitting Data into Train and Test
# =============================================================================
from sklearn.model_selection import train_test_split

X = norm_df.drop('Purchased', axis = 1)
y = norm_df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    random_state=42,
    test_size=0.2
    )

# Balancing the Data

from collections import Counter
Counter(y_train)
# {0.0: 192, 1.0: 112}

# Balancing Training Data using SMOTE
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# After SMOTE
Counter(y_train_resampled)
# {0.0: 192, 1.0: 192}

# =============================================================================
# Model Training
# =============================================================================
from sklearn.naive_bayes import BernoulliNB

model = BernoulliNB()

model.fit(X_train_resampled, y_train_resampled)

# =============================================================================
# Model Evaluation
# =============================================================================
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

training_accuracy = accuracy_score(model.predict(X_train_resampled), y_train_resampled)
testing_accuracy = accuracy_score(model.predict(X_test), y_test)

print(f"Trainig Accuracy of model : {training_accuracy:.2f}")
print(f"Testing Accuracy of model is : {testing_accuracy:.2}")

# Training Accuracy of model if 0.53
# Testing Accuracy of model is 0.53

print("Training Confusion Matrix")
training_matrix = confusion_matrix(model.predict(X_train_resampled), y_train_resampled)
training_matrix
# [[100,  87],
#  [ 92, 105]]

# training_matrix_df  = pd.DataFrame(training_matrix, index=['0', '1'], columns=['0', '1'])
sns.heatmap(training_matrix, cmap='coolwarm', annot=True, fmt='')

print("Testing Confusion Matrix")
testing_matrix = confusion_matrix(model.predict(X_test), y_test)
testing_matrix
# [[24, 12],
#  [24, 16]]

sns.heatmap(testing_matrix, cmap='coolwarm', annot=True, fmt='')