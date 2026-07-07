
import streamlit as st
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Download NLTK data (if not already downloaded)
# Streamlit handles these downloads gracefully on startup
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except nltk.downloader.DownloadError:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except nltk.downloader.DownloadError:
        nltk.download('wordnet')
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except nltk.downloader.DownloadError:
        nltk.download('averaged_perceptron_tagger')

download_nltk_data()

# Load the saved model and TF-IDF vectorizer
@st.cache_resource
def load_resources():
    with open('best_sentiment_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)

    with open('vector.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

model, vectorizer = load_resources()

# Initialize NLTK components for preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Preprocessing functions
def get_wordnet_pos(word):
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def preprocess_text(text):
    # Tokenization
    tokens = word_tokenize(text)
    # Stopword Removal
    filtered_tokens = [word for word in tokens if word.lower() not in stop_words]
    # Symbol Removal & Lowercasing
    cleaned_tokens = [re.sub(r'[^a-zA-Z]', '', word) for word in filtered_tokens]
    cleaned_tokens = [word.lower() for word in cleaned_tokens if word]
    # Lemmatization
    lemmatized_tokens = [lemmatizer.lemmatize(word, get_wordnet_pos(word)) for word in cleaned_tokens]
    return ' '.join(lemmatized_tokens)

# Streamlit App Layout
st.title("Sentiment Analysis App")
st.write("Enter a movie review below to predict its sentiment (positive/negative).")

user_input = st.text_area("Movie Review:", "This movie was fantastic! I loved every minute of it.", height=200)

if st.button("Predict Sentiment"):
    if user_input:
        # Preprocess the input text
        processed_review = preprocess_text(user_input)

        # Transform the processed review using the loaded TF-IDF vectorizer
        features = vectorizer.transform([processed_review])

        # Make prediction
        prediction = model.predict(features)
        sentiment = 'positive' if prediction[0] == 1 else 'negative'

        st.subheader("Prediction:")
        if sentiment == 'positive':
            st.success(f"The sentiment of the review is: **{sentiment.upper()}**")
        else:
            st.error(f"The sentiment of the review is: **{sentiment.upper()}**")

        st.subheader("Processed Review (for debugging/info):")
        st.code(processed_review)
    else:
        st.warning("Please enter a review to get a sentiment prediction.")
