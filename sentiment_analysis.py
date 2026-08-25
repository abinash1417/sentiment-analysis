import pandas as pd
import re
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")

df = pd.read_csv("IMDB Dataset.csv")
print(df.shape)
print(df.head())
print(df["sentiment"].value_counts())


stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)          # remove HTML tags (common in this dataset)
    text = re.sub(r"[^\w\s]", "", text)         # remove punctuation
    text = re.sub(r"\d+", "", text)             # remove numbers
    text = re.sub(r"\s+", " ", text).strip()    # remove extra whitespace
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

print("\nCleaning text... this may take a minute on 50,000 reviews")
df["cleaned_review"] = df["review"].apply(clean_text)
print(df[["review", "cleaned_review"]].head())


df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

X_text = df["cleaned_review"]
y = df["label"]

vectorizer = TfidfVectorizer(max_features=5000)   # limit vocabulary to top 5000 words for speed
X = vectorizer.fit_transform(X_text)

print("\nTF-IDF matrix shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"\nAccuracy: {accuracy:.4f}")
print(classification_report(y_test, predictions, target_names=["Negative", "Positive"]))


cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - Sentiment Analysis")
plt.colorbar()
plt.xticks([0, 1], ["Negative", "Positive"])
plt.yticks([0, 1], ["Negative", "Positive"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    result = model.predict(vector)
    probability = model.predict_proba(vector)
    sentiment = "Positive" if result[0] == 1 else "Negative"
    confidence = probability[0][result[0]]
    return sentiment, confidence

test_review = "This movie was absolutely fantastic, the acting was incredible and I loved every minute of it!"
sentiment, confidence = predict_sentiment(test_review)
print(f"\nTest review: '{test_review}'")
print(f"Predicted: {sentiment} (confidence: {confidence:.2%})")