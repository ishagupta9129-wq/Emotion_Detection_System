
import streamlit as st
import joblib
import re
import string
import nltk

from pathlib import Path
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)

# ---------------------------------
# LOAD NLTK STOPWORDS
# ---------------------------------

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))

# ---------------------------------
# LOAD SAVED MODEL AND VECTORIZER
# ---------------------------------

BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_models():
    model = joblib.load(BASE_DIR / "logistic_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")

    return model, vectorizer

model, vectorizer = load_models()

# ---------------------------------
# TEXT PREPROCESSING
# Same steps as your notebook
# ---------------------------------

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove URLs
    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove emojis and non-ASCII characters
    text = ''.join(
        char for char in text if char.isascii()
    )

    # Tokenization
    words = word_tokenize(text, preserve_line=True)

    # Remove stopwords
    cleaned = [
        word for word in words
        if word not in stop_words
    ]

    return ' '.join(cleaned)

# ---------------------------------
# EMOTION LABELS
# ---------------------------------

emotion_labels = {
    0: "Sadness 😢",
    1: "Anger 😠",
    2: "Love ❤️",
    3: "Surprise 😲",
    4: "Fear 😨",
    5: "Joy 😊"
}

# ---------------------------------
# STREAMLIT UI
# ---------------------------------

st.title("😊 Emotion Detection System")

st.write(
    "Discover the emotion behind your words "
    "using Machine Learning and Natural Language Processing."
)

st.divider()

st.subheader("Enter Your Text")

user_text = st.text_area(
    "Write something below:",
    placeholder="Example: I am feeling very happy today!",
    height=150
)

# ---------------------------------
# PREDICTION
# ---------------------------------

if st.button("Predict Emotion", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter some text!")

    else:

        # Preprocess input
        cleaned_text = clean_text(user_text)

        if not cleaned_text.strip():
            st.warning(
                "No meaningful text remains after preprocessing. "
                "Please enter another sentence."
            )

        else:

            # TF-IDF transformation
            text_vector = vectorizer.transform(
                [cleaned_text]
            )

            # Predict emotion
            prediction = model.predict(text_vector)[0]

            # Display prediction
            emotion = emotion_labels.get(
                int(prediction),
                str(prediction)
            )

            st.success("Emotion Detected Successfully!")

            st.markdown("### Predicted Emotion")

            st.title(emotion)

            # Prediction confidence
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    text_vector
                )[0]

                confidence = max(probabilities) * 100

                st.write(
                    f"Prediction Confidence: {confidence:.2f}%"
                )

                st.progress(
                    float(confidence / 100)
                )

            # Show cleaned text
            with st.expander("View processed text"):

                st.write(cleaned_text)

st.divider()

st.caption(
    "Developed using Python, NLP, TF-IDF "
    "and Logistic Regression."
)
