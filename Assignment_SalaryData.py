 # -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 13:17:08 2025

@author: vishal
"""

import pandas as pd

X = pd.read_csv("SalaryData_Train.csv")
y = pd.read_csv("SalaryData_Test.csv")

# =============================================================================
# Business Problem
# =============================================================================
# Business Objective?
"""

"""
# Business Constraint?
"""

"""

# =============================================================================
# Data Dictionary
# =============================================================================
# age (relevant)
"""
Type : Quantiative, Descrete
Discription : It respresent the age of person
Relevance : Relevant, it show variance in ages and affest on the salary
"""

# workclass (relevent)
"""
Type : Qualitative, ordinal
Discription : It represent the area of person working 
                just as private, local-gov, gov, etc.
Relevance : It directly related to salary of the person
"""
# eduaction (relevant)
"""
Type : Qualitative, Ordinal
Discription : It shows the highest eudcation done by person
Relevance : Relevant, it is directly relevant to the salary of the person
"""
# educationno (relevant)
"""
Type : Quantitative, Descrete
Discription : It represents the education in nubmer format
Relevance : It is also same relevant as the education
"""
# maritalstatus (irrelavant)
"""
Type : Qualitative, Nominal
Discription : It shows the person is married or not
Relevance :  it is not relavant to the salary of the person
"""
# occupation (relevant)
"""
Type : Qualitative, Nominal
Discription : IT reperesents the occupation of the person by wich it makes money
Relevance : it is direclty relevant to the salary of the person
"""
# relationship (irrelevant)
"""
Type : Qualitative, Nominal
Discription : it shows the family of the person meanwhile it could be related to the 
            expenses but not related to the salary of the person
Relevance : Irrelavant, it is not relevant to find the salary of the person
"""
# race (irrelevant)
"""
Type : Qualitative, Ordinal
Discription : It show the race of the person
Relevance : Irrelevant, it is not relevant about the salary of the person
"""
# sex (relevant)
"""
Type : Qualitative, Nominal
Discription : It represents the sexx of the person
Relevance : It could be relevant to the salary no we consider as relevant
"""
# capitalgain (relevant)
"""
Type : Quantiative, Descrete
Discription : It shows amount of profit (gain) by the person
Relevance : relevant, capital gain is related to the salary of the person
"""
# capitalloss (relevant)
"""
Type : Quantitative, Descrete
Discription : It shows amount of loss by 
Relevance : relevant, capital loss is relevant to the salary
"""
# hoursperweek (relevant)
"""
Type : Quantitative, Descrete
Discription : It shows the amount of loss by the person
Relevance : relevant, it is relevant to the salary of the person
"""
# native (relevant )
"""
Type : Qualitative, Nominal
Discription : It shows the native place of the person  where he lived
Relevance : relevant , it is relevant to the salary of the person
"""
# Salary (relevant, target column)
"""
Type : Qualitative, Nominal
Discription : It represents that the person have salary less 
                than 50,000 or grater than 50,000
Relevance : It is target column do it is damn relevant            
"""

# =============================================================================
# Data Cleaning
# =============================================================================
# NUll values
X.isna().sum()
# age              0
# workclass        0
# education        0
# educationno      0
# maritalstatus    0
# occupation       0
# relationship     0
# race             0
# sex              0
# capitalgain      0
# capitalloss      0
# hoursperweek     0
# native           0
# Salary           0

y.isna().sum()
# age              0
# workclass        0
# education        0
# educationno      0
# maritalstatus    0
# occupation       0
# relationship     0
# race             0
# sex              0
# capitalgain      0
# capitalloss      0
# hoursperweek     0
# native           0
# Salary           0

"""
There is no null values in both dataset 
Training and Testing
"""

X.duplicated().sum() # 3258
X.shape # (30161, 14)

"""There are 3258 duplicate values in 30161 total"""

X = X.drop_duplicates()
X.duplicated().sum()
"""Now there are 0 duplicate values"""

y.duplicated().sum()
"""There are 930 duplicated value in testing dataset"""

y = y.drop_duplicates()
y.duplicated().sum()
"""Now there are no duplicate valuesin the test dataset"""

# =============================================================================
# EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

# Uni-variable Analysis
# age
sns.displot(X.age, kde=True)
plt.boxplot(X.age)
"""There are OUTLIERS and age are RIGHT SKEWED"""

# capitalgain
sns.displot(X.capitalgain, kde=True)
plt.boxplot(X.capitalgain)
"""Totally OUTLIERS and totally RIGHT SKEWED"""

# capitalloss
sns.displot(X.capitalloss, kde=True)
plt.boxplot(X.capitalloss)
"""lots of OUTLIERS and RIGHT SKEWED totally"""

# hoursperweek
sns.displot(X.hoursperweek, kde=True)
plt.boxplot(X.hoursperweek)
"""there are OUTLIERS but data is NORMAL distributed"""

# =============================================================================
# Data Preprocessing
# =============================================================================
## REMOVE OUTLIERS and SKEWNESS ##
import pandas as pd
import numpy as np
from feature_engine.outliers import Winsorizer
winsor = Winsorizer(
    capping_method='iqr',
    fold=1.5,
    tail='both'
    )

# X.age
sns.displot(np.log(winsor.fit_transform(pd.DataFrame(X.age))), kde=True)
'''Now it is normally distributed ny log transformation
and removed outliers by Winsorizer by iqr capping method'''

X['new_age'] = np.log(winsor.fit_transform(pd.DataFrame(X.age)))

# X.capitalgain
# sns.displot(np.log(winsor.fit_transform(pd.DataFrame(X.capitalgain))),kde=True)
'''we have low variation for methos iqr,
so just normalize the data using normalization function'''
def normalization(x):
    return (x-x.min())/(x.max()-x.min())

sns.displot(X[['capitalgain']].apply(normalization), kde=True)
"""seems there is skewness but it his not removable"""

X['new_capitalgain'] = X[['capitalgain']].apply(normalization)

# X.capitalloss
X['new_capitalloss'] = X[['capitalloss']].apply(normalization)

# X.hoursperweek
X['new_hoursperweek'] = winsor.fit_transform(pd.DataFrame(X.hoursperweek))

plt.boxplot(X.new_hoursperweek)
sns.displot(X.new_hoursperweek, kde=True)
'''Now there are no outliers, and data is nearly normal distributed'''

# y.age
sns.displot(np.log(winsor.fit_transform(pd.DataFrame(y.age))), kde=True)
'''Now it is normally distributed ny log transformation
and removed outliers by Winsorizer by iqr capping method'''

y['new_age'] = np.log(winsor.fit_transform(pd.DataFrame(y.age)))

# y.capitalgain

sns.displot(y[['capitalgain']].apply(normalization), kde=True)
"""seems there is skewness but it his not removable"""

y['new_capitalgain'] = y[['capitalgain']].apply(normalization)

# X.capitalloss
y['new_capitalloss'] = y[['capitalloss']].apply(normalization)

# y.hoursperweek
y['new_hoursperweek'] = winsor.fit_transform(pd.DataFrame(y.hoursperweek))

plt.boxplot(y.new_hoursperweek)
sns.displot(y.new_hoursperweek, kde=True)
'''Now there are no outliers, and data is nearly normal distributed'''

##  ENCODING LABELS ##
from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

# workclass
X['new_workclass'] = lb.fit_transform(X['workclass'])
y['new_workclass'] = lb.fit_transform(y['workclass'])

# maritalstatus (Irrelevent)
X['new_maritalstatus'] = lb.fit_transform(X['maritalstatus'])
y['new_maritalstatus'] = lb.fit_transform(y['maritalstatus'])

# occupation
X['new_occupation'] = lb.fit_transform(X['occupation'])
y['new_occupation'] = lb.fit_transform(y['occupation'])

# sex
X['new_sex'] = lb.fit_transform(X['sex'])
y['new_sex'] = lb.fit_transform(y['sex'])

# native
X['new_native'] = lb.fit_transform(X['native'])
y['new_native'] = lb.fit_transform(y['native'])

# Salary (Target Column)
X['Salary'] = lb.fit_transform(X['Salary'])
y['Salary'] = lb.fit_transform(y['Salary'])

train_data = X[['new_age', 'new_workclass', 'educationno', 'new_occupation',
                   'new_sex', 'new_capitalgain', 'new_capitalloss', 'new_hoursperweek',
                   'new_native', 'Salary']]

test_data = y[['new_age', 'new_workclass', 'educationno', 'new_occupation',
               'new_sex', 'new_capitalgain', 'new_capitalloss', 'new_hoursperweek',
               'new_native', 'Salary']]

## Check Variance ##
import numpy as np
np.var(train_data)
# new_age              0.119112
# new_workclass        0.993577
# educationno          6.864953
# new_occupation      16.214641
# new_sex              0.221903
# new_capitalgain      0.006092
# new_capitalloss      0.009541
# new_hoursperweek    39.874116
# new_native          39.337388
# Salary               0.190334

np.var(test_data)
# new_age              0.124028
# new_workclass        0.933909
# educationno          6.546650
# new_occupation      16.160239
# new_sex              0.219803
# new_capitalgain      0.005934
# new_capitalloss      0.011613
# new_hoursperweek    37.739074
# new_native          34.582947
# Salary               0.185323

'''we found that there are some feature which having low variance
so we will drop them'''

from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.05)

reduced_data = selector.fit_transform(train_data)
col_names = selector.get_feature_names_out()
train_data = pd.DataFrame(reduced_data, columns=col_names)

reduced_data = selector.fit_transform(test_data)
col_names = selector.get_feature_names_out()
test_data = pd.DataFrame(reduced_data, columns=col_names)

train_data.head()
#     new_age  new_workclass  educationno  ...  new_hoursperweek  new_native  Salary
# 0  3.663562            5.0         13.0  ...              40.0        37.0     0.0
# 1  3.912023            4.0         13.0  ...              32.5        37.0     0.0
# 2  3.637586            2.0          9.0  ...              40.0        37.0     0.0
# 3  3.970292            2.0          7.0  ...              40.0        37.0     0.0
# 4  3.332205            2.0         13.0  ...              40.0         4.0     0.0

test_data.head()
#     new_age  new_workclass  educationno  ...  new_hoursperweek  new_native  Salary
# 0  3.218876            2.0          7.0  ...              40.0        37.0     0.0
# 1  3.637586            2.0          9.0  ...              50.0        37.0     0.0
# 2  3.332205            1.0         12.0  ...              40.0        37.0     1.0
# 3  3.784190            2.0         10.0  ...              40.0        37.0     1.0
# 4  3.526361            2.0          6.0  ...              32.5        37.0     0.0

## Train Data and Test Data ##

X_train = train_data.drop('Salary', axis=1)
y_train = train_data['Salary']

X_test = test_data.drop('Salary', axis=1)
y_test = test_data['Salary']

from collections import Counter
Counter(y_train)
# {0: 20023, 1: 6880}
'''Data is Imbalanced, We can use SMOTE to balance the data'''

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
resampled_X_train, resampled_y_train = smote.fit_resample(X_train, y_train)

Counter(resampled_y_train)
# {0: 20023, 1: 20023}
'''Now the Data is Balanced'''

# =============================================================================
# MultinomialNB Model Building
# =============================================================================
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(resampled_X_train, resampled_y_train)

# =============================================================================
# Model Evaluation
# =============================================================================
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

test_pred = model.predict(X_test)
testing_accuracy = accuracy_score(y_test, test_pred)

train_pred = model.predict(resampled_X_train)
training_accuracy = accuracy_score(resampled_y_train, train_pred)

print("Testing Accuracy of Model (alpha=1) : ", testing_accuracy)
print("Trainng Accuracy of Model (alpha=1) : ", training_accuracy)

# Training Accuracy : 0.67
# Testing Accuracy : 0.70

confusion_matrix = confusion_matrix(resampled_y_train, train_pred)
confusion_matrix
# [[14990,  5033],
# [ 7285, 12738]]

print("confusion matrix : ", confusion_matrix)
sns.heatmap(confusion_matrix, cmap='coolwarm', annot=True, fmt='')

classificationreport = classification_report(resampled_y_train, train_pred)
classificationreport

#               precision    recall  f1-score   support

#            0       0.67      0.75      0.71     20023
#            1       0.72      0.64      0.67     20023

#     accuracy                           0.69     40046
#    macro avg       0.69      0.69      0.69     40046
# weighted avg       0.69      0.69      0.69     40046

# =============================================================================
# Evaluating Best Model with Value of Alpha
# =============================================================================
alpha = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
accuracy = []

for a in alpha :
    naive_model = MultinomialNB(alpha=a)
    naive_model.fit(resampled_X_train, resampled_y_train)
    train = accuracy_score(resampled_y_train, naive_model.predict(resampled_X_train))
    test = accuracy_score(y_test, naive_model.predict(X_test))
    accuracy.append([train, test])
    
import matplotlib.pyplot as plt
import numpy as np

plt.plot(np.arange(1, 11), [x[0] for x in accuracy], 'r', marker='.')
plt.plot(np.arange(1, 11), [x[1] for x in accuracy], 'b', marker='.')
plt.xlabel('Alpha Value')
plt.ylabel('Accuracy')
plt.legend(['Training Accuracy', 'Testing Accuracy'])
plt.show()

"""
It shows that, we have to take a look on Data Preprocessing Method
cause at every value of Alpha there is no drastically change in the accuracy
"""

# =============================================================================
# Gaussian Model Building
# =============================================================================
from sklearn.naive_bayes import GaussianNB

gaussian_model = GaussianNB()

gaussian_model.fit(resampled_X_train, resampled_y_train)

# =============================================================================
# Gaussian Model Evaluation
# =============================================================================
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

training_accuracy = accuracy_score(gaussian_model.predict(resampled_X_train), resampled_y_train)
testing_accuracy = accuracy_score(gaussian_model.predict(X_test), y_test)

print("Guassian Model Trainng Accuracy : ",training_accuracy)
print("Guassian Model Testing Accuracy : ",testing_accuracy)

# =============================================================================
# Gaussian Model with different var_smoothing
# =============================================================================

model = GaussianNB(var_smoothing=0.5)
model.fit(resampled_X_train, resampled_y_train)

# =============================================================================
# Gaussian Model Evaluation
# =============================================================================
from sklearn.metrics import accuracy_score

training_accuracy = accuracy_score(model.predict(resampled_X_train), resampled_y_train)
testing_accuracy = accuracy_score(model.predict(X_test), y_test)

print("Training Accuracy of Gaussian Model (var_smoothing=0.5)", training_accuracy)
print("Testing Accuracy of Gaussian Model (var_smoothing=0.5)", testing_accuracy)

# =============================================================================
# Use Different value for var_smoothing
# =============================================================================

value = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
accuracy=[]
for v in value:
    Gaussian = GaussianNB(var_smoothing=v)
    Gaussian.fit(resampled_X_train, resampled_y_train)
    training_accuracy = accuracy_score(Gaussian.predict(resampled_X_train), resampled_y_train)
    testing_accuracy = accuracy_score(Gaussian.predict(X_test), y_test)
    accuracy.append([training_accuracy, testing_accuracy])
    
import matplotlib.pyplot as plt

plt.plot(np.arange(1, 11), [x[0] for x in accuracy], 'r', marker='.')
plt.plot(np.arange(1, 11), [x[1] for x in accuracy], 'b', marker='.')
plt.legend(['Training Accuracy', 'Testing Accuracy'])
plt.plot()

# =============================================================================
# GridSearchVC
# =============================================================================
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.naive_bayes import GaussianNB

model1 = MultinomialNB()
model2 = BernoulliNB()
model3 = GaussianNB()

from sklearn.model_selection import cross_val_score

score1 = cross_val_score(model1, resampled_X_train, resampled_y_train, cv=5, scoring='accuracy').mean()
score2 = cross_val_score(model2, resampled_X_train, resampled_y_train, cv=5, scoring='accuracy').mean()
score3 = cross_val_score(model3, resampled_X_train, resampled_y_train, cv=5, scoring='accuracy').mean()

print(score1, score2, score3)
"""
scores are :
    1. GaussianNB : 0.74
    2. MultinomialNB : 0.67
    3. BernoulliNB : 0.63]
    
So the weights are [2, 1, 3]
"""
from sklearn.ensemble import VotingClassifier

hard_voting = VotingClassifier(
    estimators=[('MultinomialNB', model1),
                ('BernoulliNB', model2),
                ('GaussianNB', model3)
                ],
    voting='hard',
    weights = [2, 1, 3]
    )

hard_voting.fit(resampled_X_train, resampled_y_train)

# Model Evaluation
from sklearn.metrics import accuracy_score

test_accuracy = accuracy_score(hard_voting.predict(X_test), y_test)
test_accuracy
 