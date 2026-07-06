import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

url = "https://raw.githubusercontent.com/gokulrajsomanathan74/Spam_Email_Classifier/refs/heads/main/SMSSpamCollection"
df = pd.read_csv(url, sep='\t', names=['label', 'text'])


print(f"Dataset successfully loaded! Total rows: {len(df)}")
print("Class distribution:\n", df['label'].value_counts())
print("-" * 50)

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

classifier = MultinomialNB()
classifier.fit(X_train_tfidf, y_train)

y_pred = classifier.predict(X_test_tfidf)

print("\n### Model Performance on Real Dataset ###")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))