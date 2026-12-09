<div align="center">

# 🛡️ Cyberbullying Detection Using Machine Learning

**Multi-class text classification that detects and categorizes cyberbullying in social media posts.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Accuracy](https://img.shields.io/badge/accuracy-81.95%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

[**🚀 Live Demo**](https://YOUR-APP-NAME.onrender.com) · [**📓 Notebooks**](notebooks/) · [**📊 Reports**](reports/) · [**🐞 Report a Bug**](../../issues)

</div>

---

## 📌 Overview

Online harassment takes many forms, and a simple "toxic / not toxic" label hides *what kind* of abuse is happening. This project classifies tweets into **six categories**, from the full pipeline of data exploration, preprocessing, and feature engineering to model comparison and a deployable **Flask web app** with live confidence scores.

**Highlights**

- ✅ End-to-end ML workflow: EDA → cleaning → TF-IDF → model training → evaluation
- ✅ Three models compared head-to-head on accuracy, macro F1, and training time
- ✅ Per-class error analysis that explains *why* some categories are harder than others
- ✅ Production-style web app with example inputs, confidence bars, and an automated test suite
- ✅ One-command deployment on Render (gunicorn)

---

## 🎯 Results

| Model | Accuracy | Macro F1 | Training Time |
|---|---|---|---|
| **Logistic Regression** *(final model)* | **81.95%** | **0.806** | ~12 s |
| Linear SVM | 81.89% | 0.804 | 0.87 s |
| Naive Bayes | 76.71% | 0.744 | 0.25 s |

**Per-class performance (final model)**

| Class | F1 | Comment |
|---|---|---|
| Ethnicity | **0.969** | Slurs and identity terms are highly distinctive |
| Other cyberbullying | **0.502** | Intrinsically ambiguous category |

> Full per-class breakdown and confusion matrix: see [`reports/`](reports/).

<p align="center">
  <img src="reports/chart1_model_comparison.png" width="48%" alt="Model comparison"/>
  <img src="reports/chart2_per_class_f1.png" width="48%" alt="Per-class F1"/>
</p>
<p align="center">
  <img src="reports/chart4_confusion_matrix.png" width="48%" alt="Confusion matrix"/>
  <img src="reports/chart3_wordclouds.png" width="48%" alt="Word clouds"/>
</p>

---

## 🧠 Key Findings

1. **Linear models dominate.** Logistic Regression and Linear SVM reach near-identical macro F1 (0.806 vs 0.804), consistent with the text-classification literature on sparse TF-IDF features.
2. **Performance varies wildly per class.** Ethnicity-based abuse is easy to detect (F1 = 0.969) because slurs are distinctive, while `other_cyberbullying` (F1 = 0.502) is hard.
3. **The bottleneck is the data, not the model.** All three models fail on `other_cyberbullying` in the same way. That points to label ambiguity rather than underfitting, so a bigger model is unlikely to fix it.

---

## 📂 Dataset

| | |
|---|---|
| **Source** | [Kaggle: Cyberbullying Classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) |
| **Raw size** | 47,657 tweets |
| **After cleaning** | 44,288 tweets |
| **Classes (6)** | `age` · `ethnicity` · `gender` · `religion` · `other_cyberbullying` · `not_cyberbullying` |

> ⚠️ The raw CSV is **not committed** to this repository (it is large). Download it from Kaggle and place it at:
>
> ```
> data/cyberbullying_tweets.csv
> ```

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A[Raw tweets] --> B[Exploration & cleaning]
    B --> C[Text preprocessing]
    C --> D[TF-IDF features]
    D --> E[Logistic Regression<br/>Linear SVM<br/>Naive Bayes]
    E --> F[Evaluation<br/>Accuracy · Macro F1 · Confusion matrix]
    F --> G[Flask web app]
```

| Step | Notebook |
|---|---|
| 1. Data exploration | [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) |
| 2. Preprocessing | [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) |
| 3. TF-IDF features | [`03_tfidf.ipynb`](notebooks/03_tfidf.ipynb) |
| 4. Model training & evaluation | [`04_models.ipynb`](notebooks/04_models.ipynb) |

---

## 🗂️ Project Structure

```text
cyberbullying-detection/
├── data/                      # Dataset (CSV is not committed, see above)
├── notebooks/                 # Jupyter notebooks: exploration → models
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_tfidf.ipynb
│   └── 04_models.ipynb
├── models/                    # Trained artifacts (.pkl)
│   ├── logreg_baseline.pkl
│   ├── naive_bayes.pkl
│   ├── linear_svm.pkl
│   └── tfidf_vectorizer.pkl
├── reports/                   # Figures used in the report
│   ├── chart1_model_comparison.png
│   ├── chart2_per_class_f1.png
│   ├── chart3_wordclouds.png
│   └── chart4_confusion_matrix.png
├── webapp/                    # Flask app (deployable)
│   ├── app.py
│   ├── requirements.txt
│   ├── templates/
│   ├── static/
│   └── tests/
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/lakho0543-spec/cyberbullying-detection.git
cd cyberbullying-detection
```

### 2. Run the web app

```bash
cd webapp
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000**, pick an example (or type your own text), and click **Analyze**.

### 3. Run the tests

```bash
cd webapp
python -m pytest tests/ -v
```

### 4. Reproduce the training (optional)

1. Download the dataset from Kaggle into `data/cyberbullying_tweets.csv`.
2. Run the notebooks in `notebooks/` in order (`01` → `04`). Training was done on Google Colab.

---

## ☁️ Deployment (Render)

The Flask app lives in the `webapp/` subfolder, so the **Root Directory** setting matters.

| Setting | Value |
|---|---|
| Root Directory | `webapp` |
| Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |

The app reads the `PORT` environment variable that Render provides and binds to `0.0.0.0`.

> 💤 On Render's free tier the service sleeps after 15 minutes of inactivity. The first request after that can take ~30 seconds to wake it up.

---

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| **Machine learning** | scikit-learn, pandas, NumPy, NLTK |
| **Visualization** | Matplotlib, word clouds |
| **Web** | Flask, HTML / CSS / JavaScript |
| **Testing** | pytest |
| **Deployment** | gunicorn, Render |
| **Environment** | Google Colab (training), Python 3.11 (web app) |

---

## ⚠️ Limitations & Ethical Notes

- **Ambiguous labels:** the `other_cyberbullying` class overlaps heavily with other categories, which caps achievable accuracy.
- **Dataset scope:** English-language tweets only. Slang, sarcasm, code-switching, and context are not modelled.
- **Not a moderation system:** predictions are probabilistic and can be wrong. Do not use this model to automatically penalize real users without human review.
- **Bias risk:** models trained on social media text can inherit annotation bias. Evaluate on your own data before any real-world use.

---

## 🔮 Future Work

- [ ] Try transformer models (BERT / DistilBERT) and compare against the linear baselines
- [ ] Re-examine and merge or relabel the ambiguous `other_cyberbullying` class
- [ ] Add multilingual support (Urdu, Roman Urdu)
- [ ] Add explainability (top contributing words per prediction)
- [ ] Add a CI workflow (GitHub Actions) to run tests on every push

---

## 👤 Author

**Muhammad Umar Dayo** (BAI-25S-056)
Machine Learning course project, BS Artificial Intelligence

---

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

⭐ If you found this project useful, consider giving it a star.

</div>
