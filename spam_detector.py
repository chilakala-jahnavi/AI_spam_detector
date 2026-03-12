# AI Spam Message Detector

# Step 1: Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# Step 2: Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only required columns
data = data[['v1','v2']]
data.columns = ['label','message']

print("Dataset sample:")
print(data.head())


# Step 3: Convert labels to numbers
data['label'] = data['label'].map({'ham':0, 'spam':1})


# Step 4: Split dataset
X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Step 5: Convert text to numbers (Vectorization)
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# Step 6: Train model
model = MultinomialNB()

model.fit(X_train_vec, y_train)


# Step 7: Test model
predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)


# Step 8: Test custom message
def predict_message(msg):
    
    msg_vec = vectorizer.transform([msg])
    
    prediction = model.predict(msg_vec)
    
    if prediction[0] == 1:
        print("Spam Message")
    else:
        print("Not Spam Message")


# Step 9: User input
print("\n----- Test Your Message -----")

user_msg = input("Enter a message: ")

predict_message(user_msg)