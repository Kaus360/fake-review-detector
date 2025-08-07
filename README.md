# 🧠 Fake Review Detection System

This project is a machine learning-based system designed to detect **fake product reviews** using both **natural language processing (NLP)** and **stylometric analysis**. It includes a simple desktop GUI for testing reviews locally.

---

## 🚀 Features

- Classifies reviews as **genuine** or **fake**
- Uses a combination of **TF-IDF features** and **writing style (stylometry)**
- Lightweight **Tkinter-based GUI** for quick testing
- Pre-trained models provided — no need to retrain

---

## 🛠️ Tech Stack

- Python
- scikit-learn, NLTK, Joblib
- Pandas, NumPy
- Tkinter (for GUI)

---

## 📁 Project Structure

```
YourProject/
├── GUI.py                   # Run this file to start the app
├── model.py                 # Handles prediction logic
├── train_stylo.py           # Trains stylometric classifier (if needed)
├── utils.py                 # Helper functions
├── requirements.txt         # Project dependencies
├── review_model.pkl         # Pre-trained review classifier
├── vectorizer.pkl           # TF-IDF vectorizer
├── Data/
│   └── fake reviews dataset.csv
├── models/
│   ├── stylo_model.joblib
│   └── tfidf_vectorizer.joblib
```

---

## ⚙️ Installation

1. **Clone or download** the project folder  
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python GUI.py
   ```

---

## 🧠 How It Works

- The input review is processed using a **TF-IDF vectorizer**
- Additional **stylometric features** (writing style metrics) are extracted
- These features are passed to a trained ML model which returns a **"Fake" or "Genuine"** prediction

---

## 💬 Example Use Case

Open the GUI → Paste a review → Click “Analyze” → Get the result instantly.

---

## 📌 Notes

- Dataset used: `fake reviews dataset.csv`
- You can retrain models using `train_stylo.py` if needed
- This is a **desktop-only** tool (no web server or deployment needed)

---

## 👨‍💻 Author

Made by Kaustubh Sadani
Feel free to modify, improve, or integrate into other projects.
