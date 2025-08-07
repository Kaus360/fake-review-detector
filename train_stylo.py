import pandas as pd
import joblib
import os
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# ✅ Clean stopwords list (no syntax errors)
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below between both
but by can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd
i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such
than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where
where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself
yourselves
""".split())

# ✅ Preprocess each review
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

# ✅ Ensure output directory
os.makedirs("models", exist_ok=True)

# ✅ Load and filter dataset
df = pd.read_csv("Data/fake reviews dataset.csv")
df = df[df["label"].isin(["CG", "OR"])].copy()
df = df.groupby("label").apply(lambda x: x.sample(n=5000, random_state=42)).reset_index(drop=True)
df["label"] = df["label"].map({"CG": 0, "OR": 1})

print(f"[INFO] Records used: {len(df)}")
print(f"[INFO] Label distribution:\n{df['label'].value_counts(normalize=True).round(2)}")

# ✅ Preprocess text
df["text_clean"] = df["text_"].apply(preprocess_text)

# ✅ Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text_clean"], df["label"], test_size=0.2, random_state=42
)

# ✅ TF-IDF + LinearSVC
vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LinearSVC()
model.fit(X_train_vec, y_train)

# ✅ Save trained model and vectorizer
joblib.dump(model, "models/stylo_model.joblib", compress=3)
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib", compress=3)

# ✅ Evaluation
print("[INFO] Stylometric model and vectorizer saved.")
print(classification_report(y_test, model.predict(X_test_vec)))
