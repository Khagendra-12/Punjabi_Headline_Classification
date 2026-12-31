# Punjabi Headline Classification

A Punjabi (Gurmukhi) news-headline classification project. The pipeline combines a curated labelled dataset with newly scraped headlines, compares multiple tokenization strategies and text representations, and evaluates classical machine-learning models alongside a NumPy-based deep neural network (DNN).

## Project workflow

The experiments were run in two passes:

1. **Initial dataset pass:** clean and prepare the original labelled dataset, run exploratory data analysis (EDA), generate train/validation/test splits, build text features, and train/evaluate the ML and DNN models.
2. **External-data pass:** scrape additional Punjabi news headlines, manually annotate the scraped headlines, then rerun preprocessing/EDA, feature generation, model experiments, regularization, and evaluation. The annotated scraped headlines are used as an external test set, separate from the original held-out test split.

The run log supplied with this project records the experiment outputs. The results below are taken from that log.

## Pipeline

### 1. Prepare the original labelled dataset

```bash
python dataset/clean_dataset.py
```

Downloads and combines the Punjabi SHC Train, Valid, and Test CSV files from the L3Cube-IndicNews GitHub repository. It removes blank headlines, conflicting labels and duplicates, then retains nine classes:

- Health
- Crime
- Lifestyle
- World
- Religious
- Education
- Sports
- Literature
- National

Writes `punjabi_headlines_clean.csv`, `punjabi_headlines_clean.xlsx`, and `cleaning_log.csv` in `dataset/`.

### 2. Scrape additional headlines

```bash
python dataset/scrape_headlines.py
```

Scrapes section headlines from Punjabi news websites configured in the script. It checks `robots.txt`, applies a request delay, filters for Punjabi-script headlines, and avoids headlines already present in the existing dataset and scrape workbook.

The scraper writes/updates `scraped_headlines.csv` and `scraped_headlines.xlsx` in the **current working directory**. For the preprocessing step below, place the annotated workbook at `dataset/scraped_headlines.xlsx`.

### 3. Manually annotate the scraped headlines

Review `dataset/scraped_headlines.xlsx` and fill the `final_label` column with one of the nine supported class labels. The external test set is created from these final labels; rows without a usable supported label are excluded.

### 4. Preprocessing, splitting and EDA

```bash
python preprocess_eda_split.py
```

Cleans and normalizes Punjabi text (Unicode NFC), removes invisible characters and non-letter/number symbols, removes empty and conflicting examples, and deduplicates cleaned headlines.

Creates a stratified 70/15/15 train/validation/test split using seed 42. If `dataset/scraped_headlines.xlsx` exists and contains usable `final_label` values, it also creates `data/external_test.csv` after excluding overlap with the original cleaned dataset.

EDA outputs include class-distribution and headline-length plots, per-class length statistics, and frequent training-set words.

### 5. Feature and tokenizer experiments

```bash
python features.py
```

Compares six tokenization approaches:

- Word n-grams
- Character n-grams
- Akshara-aware n-grams
- SentencePiece unigram tokenizers with vocabulary sizes 1,000, 2,000 and 4,000

Each tokenizer is paired with Bag-of-Words (BoW) and TF-IDF. The script also evaluates SVD-based representations for the generated feature matrices. Feature generation is fitted on the training split and then applied to validation, test and (when present) external-test data.

### 6. Classical ML experiments

```bash
python ml_models.py
```

Evaluates KNN, Decision Tree, Random Forest, Multinomial Naive Bayes, Logistic Regression and SVM across tokenizer/vectorizer/reducer combinations. The run log reports validation macro-F1 and selected test metrics.

### 7. DNN experiments and regularization

```bash
python dnn_experiments.py
python regularization.py
```

The DNN is implemented with NumPy in `dnn.py`; optimizer implementations are in `optimizers.py`. Experiments vary activation, initialization, learning rate, batch size, network depth/width, epochs, momentum and optimizer. Regularization experiments compare L1, L2, dropout, early stopping and combined settings.

The scripts accept an optional feature-matrix name:

```bash
python dnn_experiments.py --features sp2000_tfidf_chi2
python regularization.py --features sp2000_tfidf_chi2
```

Use `--quick` with `dnn_experiments.py` for a reduced experiment run.

### 8. Build the selected Chi-square feature matrix and evaluate

```bash
python make_chi2_features.py
python dnn_experiments.py --features sp2000_tfidf_chi2
python regularization.py --features sp2000_tfidf_chi2
python evaluate.py --features sp2000_tfidf_chi2
python tokenizer_cross_site.py
```

`make_chi2_features.py` creates the 2,000-feature SentencePiece-2000 TF-IDF matrix selected for the final DNN experiments. `evaluate.py` compares the classical ML models and DNN variants on the internal test set and external scraped test set. `tokenizer_cross_site.py` compares the best Logistic Regression configuration for each tokenizer across the two test sources.

## Results recorded in the run log

### Classical ML

| Model | Validation macro-F1 | Internal test accuracy | Internal test macro-F1 | External macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.824** | **0.858** | **0.803** | 0.615 |
| SVM | 0.822 | 0.857 | 0.802 | 0.586 |
| Naive Bayes | 0.807 | 0.842 | 0.771 | 0.593 |
| KNN | 0.772 | 0.834 | 0.761 | 0.577 |
| Random Forest | 0.763 | 0.789 | 0.737 | 0.568 |
| Decision Tree | 0.643 | 0.681 | 0.611 | 0.492 |

### DNN with `sp2000_tfidf_chi2`

| Model | Internal test accuracy | Internal test macro-F1 | External accuracy | External macro-F1 |
|---|---:|---:|---:|---:|
| Best configuration | 0.856 | 0.793 | 0.609 | 0.596 |
| Best regularized | 0.856 | **0.794** | 0.613 | **0.599** |

The regularized DNN selected dropout 0.5 based on validation performance (validation macro-F1 0.822 in the logged regularization run).

### Cross-site tokenizer comparison

| Tokenizer | Same-source macro-F1 | Other-sites macro-F1 |
|---|---:|---:|
| Akshara | 0.767 | 0.592 |
| Character | 0.788 | 0.634 |
| SentencePiece 1,000 | 0.789 | 0.587 |
| SentencePiece 2,000 | 0.803 | 0.615 |
| SentencePiece 4,000 | 0.798 | **0.655** |
| Word | 0.793 | 0.648 |

**Interpretation:** Logistic Regression with SentencePiece-2000, TF-IDF and Chi-square feature selection produced the strongest internal classical-ML result in the logged comparison. The external evaluation is materially lower than the internal test performance, indicating a cross-source generalization gap. SentencePiece-4000 had the highest other-sites macro-F1 in the logged tokenizer comparison.

## Repository structure

```text
.
├── dataset/
│   ├── clean_dataset.py
│   ├── scrape_headlines.py
│   ├── punjabi_headlines_clean.csv       # curated source dataset
│   ├── scraped_headlines.xlsx            # manually annotated scrape input
│   └── cleaning_log.csv
├── data/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── external_test.csv                 # generated when annotated data is available
│   └── features/                         # generated feature matrices
├── figures/                              # generated EDA figures
├── models/                               # generated SentencePiece models
├── results/                              # generated model and experiment outputs
├── dnn.py
├── dnn_experiments.py
├── evaluate.py
├── features.py
├── make_chi2_features.py
├── ml_models.py
├── optimizers.py
├── preprocess_eda_split.py
├── regularization.py
├── tokenizer_cross_site.py
└── requirements.txt
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .pheadp
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.pheadp\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .pheadp/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run commands from the project root so the relative dataset, data, models, figures and results paths resolve correctly.

## Notes

- The external test set depends on manual annotation in `dataset/scraped_headlines.xlsx`; scraping alone does not create final labels.
- The internal test set and external test set serve different purposes. The external set contains scraped headlines from other news sources and is useful for examining source/domain shift.
- The reported values are from the supplied run log and may differ if the data, scrape contents, random state, dependency versions or experiment settings change.
- Scraping behaviour depends on the current structure and access rules of the target websites. The script checks `robots.txt`, but users should still review each site's terms and policies before running it.
