# Text Classification — IMDB Sentiment Analysis

Binary sentiment classification of IMDB movie reviews using **BERT** (`bert-base-uncased`), with PyTorch and Hugging Face Transformers.

## Stack

- Python · PyTorch · Hugging Face Transformers · scikit-learn · pandas · matplotlib

## Project structure

- `src/dataset.py` — data loading, text cleaning, BERT tokenization, train/validation split and DataLoaders
- `src/text_classification.py` — model setup (work in progress)

## Running

1. Download the [IMDB Dataset of 50K movie reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place the CSV in the repository root (dataset files are not versioned, see `.gitignore`).
2. Install dependencies:

   ```bash
   pip install torch transformers datasets scikit-learn pandas matplotlib
   ```

3. Run:

   ```bash
   python src/dataset.py
   ```

## Notes

- Cleaning removes URLs, special characters and lowercases the reviews.
- Sequences are truncated/padded to 128 tokens; 80/20 train-validation split.
- Training runs on GPU when CUDA is available.
