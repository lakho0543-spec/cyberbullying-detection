\# 🛡️ Cyberbullying Detection Using Machine Learning



A complete multi-class text classification project that detects and categorizes

cyberbullying in social media tweets.



\*\*Author:\*\* Muhammad Umar Dayo (BAI-25S-056)  

\*\*Course:\*\* Machine Learning — BS Artificial Intelligence



\## Results



| Model | Accuracy | Macro F1 | Training Time |

|---|---|---|---|

| \*\*Logistic Regression\*\* (final) | \*\*81.95%\*\* | \*\*0.806\*\* | \~12s |

| Linear SVM | 81.89% | 0.804 | 0.87s |

| Naive Bayes | 76.71% | 0.744 | 0.25s |



\## Dataset



\- \*\*Source:\*\* \[Kaggle — Cyberbullying Classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

\- \*\*Size:\*\* 47,657 raw tweets → 44,288 after cleaning

\- \*\*Classes:\*\* 6 balanced categories (age, ethnicity, gender, religion, other cyberbullying, not cyberbullying)



\*\*To download the dataset:\*\* download from Kaggle, extract the CSV, and place it at `data/cyberbullying\_tweets.csv`.



\## Project Structure

cyberbullying-detection/

├── data/ # Dataset (CSV — not committed)

├── notebooks/ # Jupyter notebooks (exploration → models)

│ ├── 01\_data\_exploration.ipynb

│ ├── 02\_preprocessing.ipynb

│ ├── 03\_tfidf.ipynb

│ └── 04\_models.ipynb

├── models/ # Trained models (.pkl)

│ ├── logreg\_baseline.pkl

│ ├── naive\_bayes.pkl

│ ├── linear\_svm.pkl

│ └── tfidf\_vectorizer.pkl

├── reports/ # Figures for the report

│ ├── chart1\_model\_comparison.png

│ ├── chart2\_per\_class\_f1.png

│ ├── chart3\_wordclouds.png

│ └── chart4\_confusion\_matrix.png

└── webapp/ # Flask web app (deployable)

├── app.py

├── requirements.txt

├── templates/

├── static/

└── tests/



text



\## Quick Start



\### 1. Explore the project

Open the notebooks in `notebooks/` — they follow the pipeline from raw data to trained models.



\### 2. Run the web app

```bash

cd webapp

pip install -r requirements.txt

python app.py

Open http://localhost:5000.



3\. Run the tests

bash

cd webapp

python -m pytest tests/ -v

Tech Stack

ML: scikit-learn, pandas, NumPy, NLTK



Web: Flask, HTML/CSS/JS



Testing: pytest



Environment: Google Colab (training), local Python 3.11 (web app)



Key Findings

Linear models dominate: LR and SVM achieve near-identical macro F1 (0.806 vs 0.804), consistent with text-classification literature.



Per-class performance varies wildly: Ethnicity F1 = 0.969 (slurs are distinctive), but other\_cyberbullying F1 = 0.502 (class is intrinsically ambiguous).



The real limitation is data, not model: All three models fail on other\_cyberbullying equally — evidence of label ambiguity, not underfitting.



License

MIT — see LICENSE.

