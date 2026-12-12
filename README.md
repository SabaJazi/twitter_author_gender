# Twitter Author Gender Classification via NLP & Stylistic Profiling

A natural language processing (NLP) and machine learning pipeline for **author profiling**—predicting author gender attributes from noisy, short-form social media posts using lexical, stylistic, and statistical text representations.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20%26%20Classification-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Curation%20%26%20EDA-150458?style=flat&logo=pandas&logoColor=white)

---

## Overview

Short-form social media text presents distinct modeling challenges: strict character limits, informal slang, abbreviations, emojis, punctuation noise, and heavy class or topic skew. This repository builds an end-to-end author profiling workflow to isolate linguistic and stylistic signals across user timelines:

- **Social Text Normalization:** Cleans URLs, user mentions, hashtags, and noisy artifacts while preserving high-signal stylistic cues (punctuation patterns, emoji/emoticon usage, character casing, and function words).
- **Multi-Level Feature Engineering:** Combines word and character n-gram TF-IDF vectors with handcrafted stylistic and lexical richness features.
- **Model Benchmarking & Error Analysis:** Evaluates multiple supervised classifiers using stratified cross-validation and inspects false-positive/false-negative linguistic patterns.

---

## Methodology & Pipeline

![NLP Classification Pipeline](assets/pipeline.png)

1. **Data Curation & Preprocessing:**
   - Filters non-English or spam entries, handles missing metadata, and aggregates tweet-level or user-level text streams with leakage-free train/validation/test splits.
2. **Feature Extraction:**
   - **Lexical Features:** Word n-grams $(1, 2)$ and character n-grams $(3, 5)$ weighted via sublinear TF-IDF to capture morphological and spelling variations.
   - **Stylistic & Structural Signals:** Tweet length distributions, punctuation frequency, capitalization ratios, hashtag/mention density, and emoji/emoticon polarity cues.
3. **Classification & Hyperparameter Tuning:**
   - Benchmarks linear and ensemble classifiers (e.g., Logistic Regression, Linear SVC, Multinomial Naive Bayes, Random Forest / Gradient Boosting) with grid search over regularization and n-gram ranges.
4. **Evaluation & Interpretability:**
   - Evaluates macro/weighted F1-score and ROC-AUC, extracting top-weighted n-grams per class to verify that models rely on generalizable stylistic cues rather than dataset artifacts.

---

## Quickstart

### 1. Clone the repository
git clone [https://github.com/SabaJazi/twitter_author_gender.git](https://github.com/SabaJazi/twitter_author_gender.git)
cd twitter_author_gender

### 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Run preprocessing, training, and evaluation
python src/main.py

---

### Ethical Considerations
Automated author profiling models reflect statistical patterns present in historical social media corpora and can encode demographic or topical biases. This repository is intended strictly for academic research and NLP bench marking, not for automated demographic inference in production decision-making.
