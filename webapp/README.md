\# 🛡️ Cyberbullying Detection — Web App



A multi-class tweet classifier that detects and categorizes cyberbullying using

Logistic Regression. Built with Flask + scikit-learn.



\*\*Author:\*\* Muhammad Umar Dayo (BAI-25S-056)  

\*\*Course:\*\* Machine Learning  

\*\*Model:\*\* Logistic Regression — Macro F1 = 0.806, Accuracy = 81.95%



\## Features



\- \*\*6-class classification:\*\* age, ethnicity, gender, religion, other cyberbullying, not cyberbullying

\- \*\*Confidence scores\*\* for all 6 classes — not just the top prediction

\- \*\*Transparent cleaning\*\* — see exactly what the model receives

\- \*\*Prediction history\*\* — last 10 analyses saved in browser

\- \*\*Dark mode\*\* — persisted per-user

\- \*\*Professional API:\*\* health-check endpoint, input validation, proper HTTP status codes, request logging



\## Quick Start



\### Prerequisites

\- Python 3.9+

\- The trained model files in `../models/`:

&#x20; - `logreg\_baseline.pkl`

&#x20; - `tfidf\_vectorizer.pkl`



\### Installation



```bash

pip install -r requirements.txt

