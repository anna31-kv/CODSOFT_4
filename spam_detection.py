import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import joblib
import os

print("Libraries imported successfully!")

df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only the label and message columns
df = df[["v1", "v2"]].copy()

# Rename columns
df.columns = ["label", "message"]

print(df.head())
print(df.shape)
# Check dataset information
print(df.info())

# Check for missing values
print(df.isnull().sum())

# Check for duplicate messages
print("Duplicate rows:", df.duplicated().sum())

# Count ham and spam messages
print(df["label"].value_counts())
# Remove duplicate rows
df = df.drop_duplicates()

# Reset index
df = df.reset_index(drop=True)

# Check updated dataset shape
print("Shape after removing duplicates:", df.shape)

# Check updated class distribution
print(df["label"].value_counts())

label_counts = df["label"].value_counts()
# Plot the distribution
plt.figure(figsize=(7, 5))

sns.barplot(
    x=label_counts.index,
    y=label_counts.values
)

plt.title("Distribution of Ham and Spam Messages")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")

plt.show()

label_percentage = df["label"].value_counts(normalize=True) * 100

print(label_percentage)

# Display 5 ham messages
print("HAM MESSAGES:")
print(df[df["label"] == "ham"]["message"].head())

# Display 5 spam messages
print("\nSPAM MESSAGES:")
print(df[df["label"] == "spam"]["message"].head())
# Step 8: Display sample ham and spam messages

ham_messages = df[df["label"] == "ham"]["message"].head()
print(ham_messages)

spam_messages = df[df["label"] == "spam"]["message"].head()
print(spam_messages)

# Step 9: Convert messages to lowercase
df["message"] = df["message"].str.lower()

# Display sample messages
print(df["message"].head())

# Remove punctuation and extra spaces
df["message"] = df["message"].apply(
    lambda text: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text)).strip()
)

print(df["message"].head())

# Step 11: Separate input and output

X = df["message"]
y = df["label"]

print("Input shape:", X.shape)
print("Output shape:", y.shape)

# Step 12: Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training messages:", X_train.shape)
print("Testing messages:", X_test.shape)

# Step 13: Apply TF-IDF after splitting

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

# Step 14: Train Multinomial Naive Bayes

# Create the model
nb_model = MultinomialNB()

# Train the model
nb_model.fit(X_train_tfidf, y_train)

print("Multinomial Naive Bayes model trained successfully!")

# Step 15: Predict using Multinomial Naive Bayes

y_pred_nb = nb_model.predict(X_test_tfidf)

print("First 10 Actual Labels:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Labels:")
print(y_pred_nb[:10])
# Step 17: Evaluate Multinomial Naive Bayes
accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("Naive Bayes Accuracy:", accuracy_nb * 100, "%")
# Classification report for Naive Bayes
print(classification_report(y_test, y_pred_nb))

# Step 18: Confusion Matrix for Naive Bayes

cm_nb = confusion_matrix(y_test, y_pred_nb, labels=["ham", "spam"])

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_nb,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()

# Step 19: Train Logistic Regression

# Create the model
lr_model = LogisticRegression(max_iter=1000)

# Train the model
lr_model.fit(X_train_tfidf, y_train)

print("Logistic Regression model trained successfully!")

# Step 20: Predict using Logistic Regression

y_pred_lr = lr_model.predict(X_test_tfidf)

print("First 10 Actual Labels:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Labels:")
print(y_pred_lr[:10])

# Step 21: Evaluate Logistic Regression

accuracy_lr = accuracy_score(y_test, y_pred_lr)

print("Logistic Regression Accuracy:", accuracy_lr * 100, "%")
print(classification_report(y_test, y_pred_lr))

# Step 22: Confusion Matrix for Logistic Regression

cm_lr = confusion_matrix(
    y_test,
    y_pred_lr,
    labels=["ham", "spam"]
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()

# Step 23: Compare both models

comparison = pd.DataFrame({
    "Model": ["Multinomial Naive Bayes", "Logistic Regression"],
    "Accuracy": [
        accuracy_nb,
        accuracy_lr
    ],
    "Spam Precision": [1.00, 0.99],
    "Spam Recall": [0.59, 0.73],
    "Spam F1-Score": [0.74, 0.84]
})

print(comparison)

# Step 24: Test with custom SMS messages

custom_messages = [
    "Congratulations! You have won a free prize. Claim now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! You have won 5000 dollars. Call now!",
    "I will reach home in 10 minutes."
]

# Convert messages using the already trained TF-IDF vectorizer
custom_messages_tfidf = tfidf.transform(custom_messages)

# Predict using Logistic Regression
custom_predictions = lr_model.predict(custom_messages_tfidf)

# Display predictions
for message, prediction in zip(custom_messages, custom_predictions):
    print("\nMessage:", message)
    print("Prediction:", prediction.upper())
# Step 25: Save trained models
# Create models folder
os.makedirs("models", exist_ok=True)

# Save Logistic Regression model
joblib.dump(lr_model, "models/spam_classifier.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")

# Step 26: Load saved model and vectorizer

loaded_model = joblib.load("models/spam_classifier.pkl")

loaded_tfidf = joblib.load("models/tfidf_vectorizer.pkl")

print("Saved model and vectorizer loaded successfully!")
# Test prediction using loaded model

test_message = ["Congratulations! You have won a free gift!"]

message_tfidf = loaded_tfidf.transform(test_message)

prediction = loaded_model.predict(message_tfidf)

print("Message:", test_message[0])
print("Prediction:", prediction[0].upper())

comparison.to_csv("results/model_comparison.csv", index=False)
print("Model comparison saved!")
# Save confusion matrices as images
#for Naive Bayes
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_nb,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig("results/naive_bayes_confusion_matrix.png",
            dpi=300, bbox_inches="tight")

plt.show()
#for logistic regression
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig("results/logistic_regression_confusion_matrix.png",
            dpi=300, bbox_inches="tight")

plt.show()