# 📧 Spam Email Detector v2 — with Explainability

A machine learning system that classifies emails/SMS as **Spam** or **Ham**, and — unlike most spam classifiers — shows you **why** it made that call, word by word.

This is a modernized rebuild of my original [Spam-Email-Detection](https://github.com/KalyanM45/Spam-Email-Detection) project. The pipeline architecture and multi-model comparison approach are carried over; the additions are explainability, a real dataset with proper preprocessing, and a cleaner UI.

## ✨ What's new in v2

| | v1 (original) | v2 (this repo) |
|---|---|---|
| Prediction | Label only ("spam"/"ham") | Label + confidence + **word-level explanation** |
| Why it's spam | Not shown | Contributing words highlighted directly in the message |
| Models compared | Multiple (SVM, LR, DT, RF) | Same idea, extended with Naive Bayes as a text-classification baseline |
| Model selection | Manual | Automatic — picks the best model by test-set F1 |
| Vectorization | — | TF-IDF with unigrams + bigrams, custom text cleaning (URLs, money symbols, numbers normalized) |
| UI | Single-email / batch tabs | Same two modes, plus a **Model Performance** tab comparing all candidates |

## 🧠 How the explainability works

For linear models (Logistic Regression, calibrated Linear SVM — the models that usually win on this task), the app reads the model's learned per-word coefficients and multiplies them by each word's TF-IDF weight in the message being classified. This shows exactly which words pushed the prediction toward spam (red highlight) or ham (green highlight), and it's the model's *actual* reasoning — not a post-hoc approximation.

For non-linear models (Random Forest), it falls back to an occlusion method: remove one word at a time and measure how much the predicted spam probability changes.

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **Frontend**: Streamlit
- **ML**: scikit-learn (Logistic Regression, Linear SVM, Random Forest, Naive Bayes)
- **Data**: pandas, custom lightweight text cleaner (no NLTK download required)

## 📂 Project Structure

```
├── app.py                     # Streamlit app (single message / batch / model performance)
├── requirements.txt
├── data/
│   └── spam.csv                # Labeled dataset (SMS Spam Collection, ~5.5k messages)
├── artifacts/                  # Trained model + vectorizer + metrics (checked in, ready to use)
├── src/
│   ├── config/config.py        # Paths, hyperparameters, model candidates
│   ├── components/
│   │   ├── data_ingestion.py       # Load + clean + split data
│   │   ├── data_transformation.py  # TF-IDF vectorization
│   │   ├── model_trainer.py        # Trains & cross-validates all candidate models
│   │   └── explainer.py            # Word-level explanations
│   ├── pipeline/
│   │   ├── training_pipeline.py    # End-to-end training entrypoint
│   │   └── predict_pipeline.py     # Loads artifacts, serves predictions
│   └── utils/
│       ├── logger.py
│       └── text_cleaning.py
└── logs/
```

## ⚡ Installation

```bash
git clone https://github.com/<your-username>/spam-email-detector.git
cd spam-email-detector
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 🖥️ Usage

### Run the app

Pretrained artifacts are already included in `artifacts/`, so this works immediately:

```bash
streamlit run app.py
```

- **Single Message tab** — paste a message, get a label, confidence score, and highlighted words explaining the decision.
- **Batch tab** — upload a `.mbox` archive or a `.csv` (with a `text` column) to classify many messages at once and download results.
- **Model Performance tab** — see cross-validation and test metrics for every candidate model.

### Retrain from scratch

```bash
python -m src.pipeline.training_pipeline
```

This re-runs the full pipeline (ingest → vectorize → train & compare 4 models → save the best) and overwrites `artifacts/`.

## 📊 Current Model Performance

Trained on the SMS Spam Collection dataset (5,169 messages after de-duplication, ~13% spam).

| Model | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---|---|---|---|---|
| **Linear SVM** ✅ best | 0.943 | 0.984 | 0.945 | 0.924 | 0.934 |
| Random Forest | 0.915 | 0.977 | 0.974 | 0.840 | 0.902 |
| Logistic Regression | 0.814 | 0.972 | 0.947 | 0.824 | 0.882 |
| Naive Bayes | 0.894 | 0.970 | 0.981 | 0.779 | 0.868 |

The linear SVM wins on F1, which matters most here since the dataset is imbalanced (~13% spam) — accuracy alone would be misleadingly high for a model that just predicted "ham" every time.

## 🤝 Contributing

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes
4. Push and open a Pull Request

## 📝 License

Distributed under the MIT License.

## Acknowledgements

- Rebuilt from the original [Spam-Email-Detection](https://github.com/KalyanM45/Spam-Email-Detection) by Hema Kalyan Murapaka.
- Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida & Hidalgo, 2011, UCI ML Repository).
