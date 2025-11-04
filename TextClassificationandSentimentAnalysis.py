# --- Sentiment Analysis using Logistic Regression ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Sample dataset (You can load a CSV instead)
data = {
    'text': [
        "I love this product! It's amazing.",
        "This is the worst experience ever.",
        "I am very happy with the service.",
        "The movie was terrible and boring.",
        "Absolutely fantastic performance!",
        "I don't like this item at all."
    ],
    'label': ['positive', 'negative', 'positive', 'negative', 'positive', 'negative']
}

df = pd.DataFrame(data)

# Step 1: Split data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

# Step 2: Convert text to bag-of-words features
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 3: Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Step 4: Predict and evaluate
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 5: Try custom input
sample = input("\nEnter a sentence for sentiment analysis: ")
sample_vec = vectorizer.transform([sample])
print("Predicted Sentiment:", model.predict(sample_vec)[0])

#       Input Sentence	                           Expected Output
# I really love this product!	            Predicted Sentiment: positive
# The experience was wonderful.	            Predicted Sentiment: positive
# This is amazing and works perfectly.     	Predicted Sentiment: positive
# Absolutely fantastic movie!	            Predicted Sentiment: positive
# I am so happy with the results.	        Predicted Sentiment: positive