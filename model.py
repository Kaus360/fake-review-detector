import pandas as pd
import joblib
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", '', text)
    text = re.sub(r'\\@\\w+|\\#', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\\d+', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)

def guess_review_source(text):
    lower = text.lower()
    if "delivery" in lower or "shipping" in lower:
        return "Amazon/Flipkart"
    elif "stay" in lower or "hotel" in lower:
        return "TripAdvisor/Booking"
    elif "food" in lower or "taste" in lower:
        return "Zomato/Swiggy"
    else:
        return "Generic site"

def load_all_models():
    model_main = joblib.load("review_model.pkl")
    vec_main = joblib.load("vectorizer.pkl")
    model_stylo = joblib.load("models/stylo_model.joblib")
    vec_stylo = joblib.load("models/tfidf_vectorizer.joblib")
    return model_main, vec_main, model_stylo, vec_stylo

def combined_prediction(text, model_main, vec_main, model_stylo, vec_stylo):
    clean = clean_text(text)
    x_main = vec_main.transform([clean])
    x_stylo = vec_stylo.transform([clean])

    prob_main = model_main.decision_function(x_main)[0]
    prob_stylo = model_stylo.decision_function(x_stylo)[0]

    # Map decision scores to [0, 1]
    prob_main = 1 / (1 + pow(2.718, -prob_main))
    prob_stylo = 1 / (1 + pow(2.718, -prob_stylo))

    final_score = (prob_main + prob_stylo) / 2
    final_label = "Fake" if final_score > 0.5 else "Genuine"

    return {
        "final_label": final_label,
        "main_model": "Fake" if prob_main > 0.5 else "Genuine",
        "main_prob": round(prob_main * 100, 2),
        "stylo_model": "Fake" if prob_stylo > 0.5 else "Genuine",
        "stylo_prob": round(prob_stylo * 100, 2),
        "combined_score": round(final_score * 100, 2),
        "source": guess_review_source(text)
    }

def train_model(dataset_path="Data/fake reviews dataset.csv"):
    df = pd.read_csv(dataset_path)
    df = df[df["label"].isin(["CG", "OR"])].copy()
    df = df.groupby("label").apply(lambda x: x.sample(n=5000, random_state=42)).reset_index(drop=True)
    df["label"] = df["label"].map({"CG": 0, "OR": 1})

    print(f"[INFO] Records used: {len(df)}")
    print(f"[INFO] Label distribution:\\n{df['label'].value_counts(normalize=True).round(2)}")

    df["text_clean"] = df["text_"].apply(clean_text)
    X = df["text_clean"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LinearSVC()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print("[INFO] Evaluation on test set:")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "review_model.pkl", compress=3)
    joblib.dump(vectorizer, "vectorizer.pkl", compress=3)
    print("[INFO] Main model and vectorizer saved.")

    return model, vectorizer

if __name__ == "__main__":
    train_model()
