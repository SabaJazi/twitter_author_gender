# Twitter Author Gender Classification via BERT & Emoji-Aware NLP

An end-to-end natural language processing (NLP) and deep learning pipeline for **author profiling**—predicting author gender attributes (`Female` vs. `Male`) from **99,519 short-form social media posts** using **fine-tuned BERT embeddings**, **multi-scale 1D CNNs**, and **UTF-8 byte-level emoji semantic decoding**.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%26%20TF--Hub-BERT%20%7C%20CNN-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Evaluation%20%26%20Splits-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Corpus-99.5K%20Tweets-2EA44F?style=flat)

---

## Overview

Short-form social media text is noisy and information-dense: tweets average **15 words (123 characters)** and rely heavily on non-standard byte-encoded emojis, retweets, hashtags, and informal phrasing to convey author voice. This repository investigates how transformer representations and emoji-aware text normalization impact author gender classification:

- **Large-Scale Corpus Curation (`01_data_curation_and_eda.ipynb`):** Aggregated and balanced **99,519 tweets** (`49,762` Male, `49,757` Female) with stratified train/validation/test partitioning and retweet filtering (`train_no_rt.csv`) to prevent copied timeline leakage.
- **UTF-8 Byte-Level Emoji Decoding (`data/emojies.txt`):** Built a custom lookup dictionary across **842 Unicode byte sequences** (`\xF0\x9F\x98\x82` $\rightarrow$ `FACE WITH TEARS OF JOY`) alongside URL and HTML artifact stripping so emotional/stylistic emoji cues are preserved as semantic text tokens rather than discarded.
- **Deep Learning & Transformer Modeling (`02_bert_tokenizer_cnn.ipynb`, `03_bert_finetuning_eval.ipynb`):**
  1. **BERT WordPiece Tokenizer + Multi-Kernel 1D CNN:** Parallel `Conv1D` branches (`kernel_size = 2, 3, 4`) with global max pooling over WordPiece token sequences.
  2. **Pretrained BERT (`bert_en_uncased_L-12_H-768_A-12`) Classifier:** End-to-end TensorFlow Hub BERT preprocessing and 12-layer Transformer encoding (`H=768, A=12`) paired with dropout regularization (`0.1`) and sigmoid classification.

---

## Pipeline Architecture

```text
Raw Male & Female Tweet Streams (99,519 posts)
        │
        ▼
[1. Data Curation & Noise Filtering]
  ├── Balanced Class Merging & Stratified Splits
  ├── Retweet Filtering (b'RT ...) & URL Stripping
  └── UTF-8 Byte Emoji Decoding (842 Emoji Descriptions)
        │
        ├──────────────────────────────────────────┐
        ▼                                          ▼
[2A. WordPiece + Multi-Kernel 1D CNN]     [2B. BERT Transformer Classifier]
  ├── BERT FullTokenizer                    ├── TF-Hub BERT En Uncased Preprocess
  ├── Embedding (dim=200)                   ├── BERT L-12 H-768 A-12 Encoder
  ├── Parallel Conv1D (k=2, 3, 4)           ├── Dropout (0.1)
  └── GlobalMaxPool1D → Dense (256)         └── Dense Sigmoid Output
        │                                          │
        └────────────────────┬─────────────────────┘
                             ▼
            [3. Evaluation & Error Analysis]
              └── Accuracy, Precision, Recall & Confusion Matrix
```

---

## Results & Evaluation

Evaluated on the held-out test set (`4,678` non-retweet posts), the **BERT (`L-12_H-768_A-12`)** classifier achieved **78.13% accuracy** with balanced performance across both classes:

| Metric / Class | Score | Details |
| :--- | :---: | :--- |
| **Test Accuracy** | **78.13%** | Held-out test evaluation (`loss: 0.4708`) |
| **Precision** | **76.00%** | Binary classification threshold `0.5` |
| **Recall** | **79.04%** | Binary classification threshold `0.5` |
| **Male Class Recall** | **77.31%** | `1,894` True Positives / `2,450` samples |
| **Female Class Recall** | **79.04%** | `1,761` True Positives / `2,228` samples |

![BERT Confusion Matrix](assets/bert_confusion_matrix.png)

---

## Repository Structure

```text
twitter_author_gender/
├── assets/
│   ├── tweet_length_distribution.png   # Word-count distribution across 99.5K tweets
│   ├── bert_training_curves.png        # Training accuracy, precision, recall, and loss curves
│   └── bert_confusion_matrix.png       # Normalized test-set confusion matrix (78.13% accuracy)
├── data/
│   ├── raw/
│   │   ├── male/                       # Raw male author tweet CSV shards (49,762 posts)
│   │   └── female/                     # Raw female author tweet CSV shards (49,757 posts)
│   ├── emojies.txt                     # 842 UTF-8 byte sequence to text descriptions
│   ├── train.csv                       # Full shuffled Male/Female dataset
│   ├── train_no_rt.csv                 # Retweet-filtered dataset
│   └── test.csv                        # Held-out test split
├── notebooks/
│   └── eda_and_error_analysis.ipynb    # Corpus EDA, visualizations, and prediction error analysis
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   # Shard merging, retweet filtering, and emoji byte decoding
│   ├── models.py                       # TF-Hub BERT classifier and Multi-Kernel 1D CNN architectures
│   └── train.py                        # CLI training, evaluation, and model export script
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone [https://github.com/SabaJazi/twitter_author_gender.git](https://github.com/SabaJazi/twitter_author_gender.git)
cd twitter_author_gender

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Preprocess raw tweet shards and decode emojis
python -m src.preprocess

# 5. Train and evaluate the BERT classifier
python -m src.train --data data/train_no_rt.csv --epochs 5
```

---

## Citation

If you use this codebase or methodology in your research, please cite our IEEE CSCI 2024 paper:

```bibtex
@inproceedings{jazi2024twitter_gender,
  author    = {Jazi, Saba Y.},
  title     = {NLP Stylistic \& Polarity Analysis in Short Text},
  booktitle = {2024 International Conference on Computational Science and Computational Intelligence (CSCI)},
  year      = {2024},
  publisher = {IEEE},
  url       = {[https://github.com/SabaJazi/twitter_author_gender](https://github.com/SabaJazi/twitter_author_gender)}
}
```

---

## Ethical Considerations
Automated author profiling models reflect statistical patterns present in historical social media corpora and can encode demographic or topical biases. This repository is intended strictly for academic research and NLP benchmarking, not for automated demographic inference in production decision-making.
