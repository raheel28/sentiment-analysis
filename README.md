# IMDb review sentiment analysis

This Python script classifies movie reviews as positive or negative. It samples 4,000 IMDb reviews, removes punctuation and stop words, then trains a logistic regression classifier on TF-IDF features.

## Run locally

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python sentiment_analysis.py
```

The first run downloads IMDb reviews and the NLTK stop words. The script prints classification metrics and displays a confusion matrix. Close the plot to see predictions for the sample reviews.

The script pools samples from the original splits and makes a new 80/20 split. Scores vary across runs because the initial sample is random.
