# -*- coding: utf-8 -*-
"""
Created on Fri Jul 25 22:45:02 2025

@author: vishal
"""

# =============================================================================
# 1. BUSINESS PROBLEM
# =============================================================================
import pandas as pd
df = pd.read_csv("Disaster_tweets_NB.csv")
# 1.1 What is business objetive ?
"""
Sentiment Analysis
Trend Detection
Public Opinion & Support
"""
# 1.2 Business Constraint
"""
Limited Tweets
Fake Tweets
Language Problem
"""

# =============================================================================
# 2. Data Dictionary
# =============================================================================

# |-----------------|------------------------|-----------------------------------|------------------------------------------------------------|
# | Name of Feature |        Type            |   Discription                     |                       Relevence                            |
# |-----------------|------------------------|-----------------------------------|------------------------------------------------------------|
# |        id       | Qualitative, Nominal   | Tweeter User ID                   | Irrelavant, id dosnet provide any useful information       |
# |     keyword     | Qualitative, Nominal   | Keyword related to Tweet          | Irrelevant, it provide info about the tweet (main focus)     |
# |     location    | Qualitative, Nominal   | location from where Tweet is made | Irrelevant, it provide info tweeter's location               |
# |     text        | Qualitative, Nominal   | tweet                             | Irrelevant, it shows the sentimetn and describe the user     |
# |     target      | Quantitative, Descrete | label for Fake() or Real()        | Irrelevant, it is target column which show tweet fake or real|
# |-----------------|------------------------|-----------------------------------|------------------------------------------------------------|

df = df[['text', 'target']]

# =============================================================================
# 3. DATA PRE-PROCESSING
# =============================================================================
# 3.1 Data Cleaning
# Feeling Null Values
# from sklearn.impute import SimpleImputer
# import numpy as np
# mode_imputer = SimpleImputer(missing_values=np.nan, strategy='most_frequent')

"""If we use mode_imputer which create replace the null value with most
frequent value in the column which create problem while training the model
in other way we can do one thing, we can simply replace Null Value with 
Unknown word in the dataset"""
df.isna().sum()
# id             0
# keyword       61
# location    2533
# text           0
# target         0

df = df.fillna('Unknown')

# 3.2 Feature Engineering
import re
def cleaning_text(x):
    x = re.sub("[^a-zA-Z'']", " ", x).lower()
    w = []
    for word in x.split(" "):
        if len(word)>3:
            w.append(word)
    return " ".join(w)

# Try the function
print(cleaning_text("Hey , I am here to teach you about machine learning"))
print(cleaning_text("My name id ridd richard"))

df.text = df.text.apply(cleaning_text)

# from sklearn.preprocessing import LabelEncoder
# lb = LabelEncoder()
# df['encoded_keyword'] = lb.fit_transform(df.keyword)
# df['encoded_location'] = lb.fit_transform(df.location)

# df = df.drop(['keyword', 'location'], axis=1)

# =============================================================================
# 4. EDA (Exploratory Data Analysis)
# =============================================================================
import seaborn as sns
import matplotlib.pyplot as plt

# 4.1 plot keyword in datasets
# sns.countplot(df, x = df.keyword)
df.keyword.value_counts()

# 4.2 plot location in datasets
df.location.value_counts()

# =============================================================================
# Model Selection
# =============================================================================
df.shape #(7613, 5)
df = df.loc[df.text!=" ",:]
df.shape #(7613, 5)

from sklearn.model_selection import train_test_split
train_tweet, test_tweet = train_test_split(
    df,
    random_state=42,
    test_size=0.2
    )

# =============================================================================
# 5. Data Preprocessing
# =============================================================================
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

def split_into_word(x):
    return [word for word in x.split(" ")]

tweet_bow = CountVectorizer(analyzer=split_into_word).fit(df.text)

all_tweet_matrix = tweet_bow.transform(df.text)

train_tweet_matrix = tweet_bow.transform(train_tweet.text)

test_tweet_matrix = tweet_bow.transform(test_tweet.text)

tfidf_transformer = TfidfTransformer().fit(all_tweet_matrix)

train_tweet_tfidf = tfidf_transformer.transform(train_tweet_matrix)

test_tweet_tfidf = tfidf_transformer.transform(test_tweet_matrix)

# =============================================================================
# Model Training and Testing
# =============================================================================
from sklearn.naive_bayes import MultinomialNB
# import numpy as np

# train_data = pd.DataFrame(train_tweet_tfidf, train_tweet.encoded_keyword, train_tweet.encoded_location)
model = MultinomialNB()

model.fit(train_tweet_tfidf, train_tweet.target)

from sklearn.metrics import accuracy_score

testing_accuracy = accuracy_score(model.predict(test_tweet_tfidf), test_tweet.target)
print(f"Testing Accuracy of the model : {testing_accuracy:.2f}")


training_accuracy = accuracy_score(model.predict(train_tweet_tfidf), train_tweet.target)
print(f"Training Accuracy of the model : {training_accuracy:.2f}")

if training_accuracy - testing_accuracy > 0.2 :
    print("OverFit")
else :
    print("BestFit")
    
# =============================================================================
# Apply SMOTE to Balance the Dataset
# =============================================================================

# Before SMOTE
train_tweet.target.value_counts()
# 0    3468
# 1    2622


from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)

resampled_X_train, resampled_y_train = smote.fit_resample(train_tweet_tfidf, train_tweet.target)

# After SMOTE
resampled_y_train.value_counts()
# 1    3468
# 0    3468

new_model = MultinomialNB()

new_model.fit(resampled_X_train, resampled_y_train)

testing_accuracy = accuracy_score(new_model.predict(test_tweet_tfidf), test_tweet.target)
print(f"Testing Accuracy of model after SMOTE : {testing_accuracy:.2f}")

training_accuracy = accuracy_score(new_model.predict(resampled_X_train), resampled_y_train)
print(f"Training Accuracy of model after SMOTE : {training_accuracy:.2f}")

if training_accuracy - testing_accuracy > 0.2 :
    print("OverFit Model")
else :
    print(f"BestFit Model with difference {training_accuracy-testing_accuracy:.2f}")
