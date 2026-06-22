# Sentiment_Analysis_NLP  — IMDB & Twitter
A machine learning pipeline for sentiment classification on two real-world datasets: IMDB movie reviews (binary) and Twitter entity-level tweets (multi-class). Built with Python, NLTK, and Scikit-learn.
This project performs sentiment analysis on two text datasets:

- IMDB movie reviews for binary sentiment classification.
- Twitter entity sentiment data for multiclass sentiment classification.

The workflow is implemented in `Sentiment_Analysis_NLP.ipynb` using text preprocessing, TF-IDF vectorization, and Logistic Regression models through scikit-learn pipelines.

## Project Structure

```text
Sentiment_Analysis/
|-- README.md
|-- requirements.txt
|-- Sentiment_Analysis_NLP.ipynb
|-- IMDB Dataset.csv
`-- twitter_training.csv
```

## Datasets

### IMDB Dataset

File name:

```text
IMDB Dataset.csv
```

Expected columns:

```text
review, sentiment
```

Source: Kaggle IMDB 50K Movie Reviews dataset.

### Twitter Dataset

File name:

```text
twitter_training.csv
```

The notebook loads this file without headers and assigns these column names:

```text
id, entity, sentiment, text
```

Source: Kaggle Twitter Entity Sentiment Analysis dataset.

## Requirements

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The notebook uses:

- `pandas` for loading datasets.
- `re` for regular-expression text cleaning.
- `nltk` for English stopwords.
- `scikit-learn` for TF-IDF, train/test split, Logistic Regression, and evaluation metrics.
- `matplotlib` and `seaborn` for visualization support.

## How To Run

1. Open `Sentiment_Analysis_NLP.ipynb` in VS Code or Jupyter Notebook.
2. Make sure the notebook kernel uses Python 3.10 or newer.

3. Confirm these files are in the notebook working directory or project folder:

   ```text
   IMDB Dataset.csv
   twitter_training.csv
   ```

4. Run the notebook cells from top to bottom.

## Processing Pipeline

The notebook uses the following steps:

1. Load the dataset with `pandas`.
2. Clean the text using `preprocess_text`.
3. Remove HTML tags, special characters, numbers, and English stopwords while keeping important negation words such as `not`, `no`, and `never`.
4. Split the dataset into stratified training and testing sets.
5. Fit TF-IDF only on the training data to avoid test-data leakage.
6. Train a Logistic Regression model.
7. Evaluate the model using accuracy and a classification report.

## Models

### IMDB Model

- Input text column: `review`
- Target column: `sentiment`
- Feature extraction: `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)`
- Model: `LogisticRegression(max_iter=1000)`
- Task: positive vs negative sentiment classification

### Twitter Model

- Input text column: `text`
- Target column: `sentiment`
- Feature extraction: `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)`
- Model: `LogisticRegression(max_iter=1000)`
- Task: multiclass sentiment classification

## Troubleshooting

If you get `ModuleNotFoundError`, install the missing package with:

```bash
python -m pip install package-name
```

If you get `FileNotFoundError`, make sure the CSV file is in the same working directory used by the notebook. You can check the current notebook folder by running:

```python
import os
print(os.getcwd())
```

Then place `IMDB Dataset.csv` and `twitter_training.csv` in that folder. 
     
#
