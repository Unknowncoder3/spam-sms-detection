# 📩 Spam SMS Detection

<p align="center">
  <b>NLP classification pipeline for identifying spam and legitimate SMS messages.</b>
</p>

<p align="center">
  <a href="https://github.com/Unknowncoder3/spam-sms-detection">Repository</a>
</p>

---

## 📌 Problem

Spam messages can contain unwanted advertising, phishing attempts and other potentially harmful content. Manual filtering does not scale, so this project explores a supervised machine-learning approach to classify SMS text automatically.

---

## 💡 Solution

The project uses a text-classification pipeline that:

1. Loads labelled SMS data.
2. Cleans and preprocesses the text.
3. Converts text into numerical features with **TF-IDF**.
4. Applies a supervised classifier.
5. Serializes the trained model and vectorizer for reuse.

```text
SMS Message
    ↓
Text Preprocessing
    ↓
TF-IDF Vectorization
    ↓
ML Classifier
    ↓
Spam / Ham
```

---

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Machine Learning | Scikit-learn |
| NLP | NLTK |
| Data | Pandas, NumPy |
| Visualization | Matplotlib |

---

## 📊 Dataset

The project uses the **SMS Spam Collection** dataset with labelled messages in two classes:

- `spam`
- `ham` (legitimate/non-spam)

The dataset is suitable for demonstrating the fundamentals of supervised text classification.

---

## 📂 Repository Structure

```text
spam-sms-detection/
├── spam.csv
├── spam_classifier_model.pkl
├── tfidf_vectorizer.pkl
├── spam_sms_detection.ipynb
├── requirements.txt
└── README.md
```

---

## ⚙️ Run Locally

```bash
git clone https://github.com/Unknowncoder3/spam-sms-detection.git
cd spam-sms-detection
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

The saved classifier and vectorizer can then be loaded for inference, or the notebook can be used to reproduce the training workflow.

---

## 📈 Evaluation

The project evaluates a supervised classifier on held-out SMS data.

For a production-quality spam filter, accuracy alone should not be treated as sufficient. Useful metrics include:

- Precision
- Recall
- F1-score
- Confusion matrix
- False-positive rate

> Reported performance depends on the dataset split, preprocessing pipeline and classifier configuration. No unsupported accuracy number is claimed here.

---

## 🎯 Skills Demonstrated

- Natural language preprocessing
- TF-IDF feature engineering
- Supervised classification
- Model persistence
- Python data processing
- ML workflow design
- Notebook-based experimentation

---

## 🔮 Future Improvements

- Compare multiple classifiers
- Add cross-validation
- Perform systematic hyperparameter tuning
- Add precision/recall/F1 dashboard
- Deploy as a Streamlit or Flask application
- Add REST API inference
- Test robustness against obfuscated spam text

---

## 👨‍💻 Author

**Snehasish Das** — Data Analyst | Applied AI Developer

- GitHub: https://github.com/Unknowncoder3
- LinkedIn: https://www.linkedin.com/in/snehasish-das-b75a551b0/

---

⭐ Explore the notebook and model artifacts to see the complete NLP classification workflow.
