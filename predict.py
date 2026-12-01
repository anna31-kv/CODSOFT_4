
import joblib

# Load saved model and vectorizer
model = joblib.load("models/spam_classifier.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

print("SMS Spam Detection System")
print("-------------------------")

# Get message from user
message = input("Enter an SMS message: ")

# Convert message into TF-IDF features
message_tfidf = tfidf.transform([message])

# Predict message category
prediction = model.predict(message_tfidf)

print("\nPrediction:", prediction[0].upper())
