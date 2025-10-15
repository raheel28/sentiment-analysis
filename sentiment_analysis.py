from datasets import load_dataset
import pandas as pd
import numpy as np
import re
import string
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

print("Downloading dataset...")
dataset = load_dataset("imdb")  

train_df = pd.DataFrame(dataset['train'])
test_df = pd.DataFrame(dataset['test'])

df = pd.concat([train_df.sample(3000), test_df.sample(1000)])  
df = df.rename(columns={"text": "review", "label": "sentiment"})

df['sentiment'] = df['sentiment'].map({0: 'negative', 1: 'positive'})

print(f"\n Dataset loaded successfully with {len(df)} reviews.")
print(df.head())



nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

df['clean_review'] = df['review'].apply(clean_text)



X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'], df['sentiment'], test_size=0.2, random_state=42
)



vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)



model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)



y_pred = model.predict(X_test_vec)
print("\n Model Evaluation Results:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))



plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()



def predict_sentiment(review):
    cleaned = clean_text(review)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]

sample_reviews = [
    "This phone is amazing! Battery lasts forever.",
    "The product broke after one week. Terrible quality.",
    "Decent performance, but not worth the price.",
    "Absolutely love it! Would recommend to everyone."
]

print("\n Sample Predictions:")
for review in sample_reviews:
    sentiment = predict_sentiment(review)
    print(f"'{review}' → {sentiment}")
