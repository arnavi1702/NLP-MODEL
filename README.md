# Sentiment Analysis Project

This project implements a sentiment analysis model to classify movie reviews as either positive or negative. The model is built using various text preprocessing techniques and machine learning algorithms, with the best-performing model deployed via a Streamlit web application.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Preprocessing Steps](#preprocessing-steps)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Deployment with Streamlit](#deployment-with-streamlit)
- [Setup and Installation](#setup-and-installation)
- [How to Run the Streamlit App](#how-to-run-the-streamlit-app)
- [Files in this Repository](#files-in-this-repository)

## Project Overview

The goal of this project is to analyze movie review texts and predict their underlying sentiment. The process involves:

1.  **Data Loading and Cleaning**: Loading the dataset and handling missing values and duplicates.
2.  **Text Preprocessing**: Tokenization, stopword removal, symbol removal, lowercasing, and lemmatization.
3.  **Feature Extraction**: Converting text data into numerical features using TF-IDF.
4.  **Model Training**: Training various classification models (Logistic Regression, Multinomial Naive Bayes, Linear SVC, Random Forest).
5.  **Model Evaluation**: Comparing models based on accuracy, precision, recall, and F1-score.
6.  **Model Persistence**: Saving the best-performing model and the TF-IDF vectorizer.
7.  **Web Application Deployment**: Creating a user-friendly interface using Streamlit for real-time sentiment prediction.

## Dataset

The project uses a dataset of movie reviews, each labeled as either 'positive' or 'negative'. The initial dataset contains 50,000 entries. After cleaning, 49,582 unique reviews remain, with an equal distribution of 25,000 positive and 25,000 negative sentiments.

## Preprocessing Steps

To prepare the text data for machine learning, the following steps were applied:

-   **Tokenization**: Breaking down text into individual words or tokens using `nltk.word_tokenize`.
-   **Stopword Removal**: Eliminating common words (e.g., 'the', 'a', 'is') that do not carry significant meaning using `nltk.corpus.stopwords`.
-   **Symbol Removal & Lowercasing**: Removing non-alphabetic characters and converting all text to lowercase to standardize the data.
-   **Lemmatization**: Reducing words to their base or root form (e.g., 'running' to 'run') using `nltk.stem.WordNetLemmatizer` and POS tagging.

## Model Training and Evaluation

After preprocessing, text features were extracted using `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) with `max_features=5000`. The dataset was split into 80% training and 20% testing sets. The following models were trained and evaluated:

-   **Logistic Regression**
-   **Multinomial Naive Bayes**
-   **Linear SVC**
-   **Random Forest Classifier**

The **Logistic Regression** model achieved the highest accuracy of **0.8870**, making it the chosen model for deployment.

## Deployment with Streamlit

A Streamlit web application (`streamlit_app.py`) has been created to provide an interactive interface for sentiment prediction. Users can input a movie review, and the app will process the text, apply the trained TF-IDF vectorizer, and predict the sentiment using the saved Logistic Regression model.

## Setup and Installation

To set up the project environment, follow these steps:

1.  **Clone the Repository (if applicable)**:
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2.  **Install Dependencies**: Install the required Python packages using `pip` and the provided `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download NLTK Data**: The `streamlit_app.py` automatically handles NLTK data downloads. However, if you are running other scripts or facing issues, you might need to manually download NLTK data (punkt, stopwords, wordnet, averaged_perceptron_tagger):
    ```python
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')
    ```

## How to Run the Streamlit App

1.  **Ensure Model and Vectorizer Files Exist**: Make sure `best_sentiment_model.pkl` and `vector.pkl` are in the same directory as `streamlit_app.py`.

2.  **Run the Streamlit Application**: Open your terminal or command prompt, navigate to the project directory, and run the Streamlit app:
    ```bash
    streamlit run streamlit_app.py
    ```

3.  **Access the App**: Streamlit will open a new tab in your web browser with the sentiment analysis application (usually at `http://localhost:8501`).

## Files in this Repository

-   `IMDB Dataset.csv`: The raw dataset containing movie reviews and their sentiments.
-   `best_sentiment_model.pkl`: The serialized (pickled) best-performing Logistic Regression model.
-   `vector.pkl`: The serialized (pickled) fitted TF-IDF vectorizer.
-   `requirements.txt`: A list of all Python dependencies required for the project.
-   `streamlit_app.py`: The Python script for the Streamlit web application.
-   `app.py`: A Flask application for the sentiment prediction (if a REST API is preferred).
