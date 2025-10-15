#  Sentiment Analysis of Product Reviews

A machine learning project that classifies product reviews as **Positive**, **Negative**, or **Neutral** using **TF-IDF** and **Logistic Regression**.  
This project fetches real review data from an **online dataset (IMDB Reviews)** and performs end-to-end sentiment analysis.

---

##  Features

- Fetches real-world review data from [Hugging Face Datasets](https://huggingface.co/datasets/imdb)
- Cleans and preprocesses text (lowercasing, stopword removal, punctuation cleanup)
- Uses TF-IDF Vectorization for text representation
- Trains a Logistic Regression model for sentiment classification
- Evaluates model performance using accuracy, precision, recall, and F1-score
- Visualizes confusion matrix with Seaborn
- Allows custom text prediction for any product review

---

##  Tech Stack

- **Python 3**
- **Libraries:** `scikit-learn`, `nltk`, `datasets`, `pandas`, `numpy`, `matplotlib`, `seaborn`

---

