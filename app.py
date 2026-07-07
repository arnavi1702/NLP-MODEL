
import flask
from flask import request, jsonify
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Download NLTK data (if not already downloaded in the environment where app.py runs)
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

# Load the saved model and TF-IDF vectorizer
with open('best_sentiment_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vector.pkl', 'rb') as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# Initialize NLTK components for preprocessing
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Preprocessing functions (copied from the notebook)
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

app = flask.Flask(__name__)

@app.route('/')
def home():
    return "<h1>Sentiment Prediction API</h1><p>Use the /predict endpoint to get sentiment predictions.</p>"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    review = data['review']

    # Preprocess the input review
    processed_review = preprocess_text(review)

    # Transform the processed review using the loaded TF-IDF vectorizer
    features = vectorizer.transform([processed_review])

    # Make prediction
    prediction = model.predict(features)
    sentiment = 'positive' if prediction[0] == 1 else 'negative'

    return jsonify({
        'review': review,
        'processed_review': processed_review,
        'sentiment_prediction': sentiment
    })

if __name__ == '__main__':
    # This is for local development. For deployment, use a production-ready WSGI server.
    app.run(host='0.0.0.0', port=5000)
