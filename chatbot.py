"""Core FAQ-matching logic: preprocessing + TF-IDF cosine similarity."""
import json
import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_PATH = Path(__file__).parent / "faqs.json"

_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_data():
    for path, name in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_data()

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, tokenize, remove stopwords, lemmatize."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and t.strip()]
    return " ".join(tokens)


class FAQBot:
    def __init__(self, faq_path: Path = FAQ_PATH, similarity_threshold: float = 0.2):
        self.faq_path = faq_path
        self.similarity_threshold = similarity_threshold
        self.faqs = json.loads(faq_path.read_text())
        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]
        self._processed_questions = [preprocess(q) for q in self.questions]
        self.vectorizer = TfidfVectorizer()
        self._faq_matrix = self.vectorizer.fit_transform(self._processed_questions)

    def get_response(self, user_question: str):
        """Return (answer, matched_question, score) for the best-matching FAQ."""
        processed = preprocess(user_question)
        if not processed.strip():
            return (
                "I didn't quite catch that — could you rephrase your question?",
                None,
                0.0,
            )
        user_vec = self.vectorizer.transform([processed])
        similarities = cosine_similarity(user_vec, self._faq_matrix)[0]
        best_idx = similarities.argmax()
        best_score = float(similarities[best_idx])

        if best_score < self.similarity_threshold:
            return (
                "Sorry, I don't have an answer for that yet. Try asking something else "
                "about Python basics (installation, syntax, data types, etc.).",
                None,
                best_score,
            )
        return self.answers[best_idx], self.questions[best_idx], best_score


if __name__ == "__main__":
    bot = FAQBot()
    print("FAQ Chatbot (type 'quit' to exit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer, matched, score = bot.get_response(q)
        if matched:
            print(f"Bot (matched: \"{matched}\", score={score:.2f}): {answer}")
        else:
            print(f"Bot: {answer}")
