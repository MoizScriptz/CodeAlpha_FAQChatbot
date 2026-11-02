# CodeAlpha_FAQChatbot

A chatbot that answers Python-basics FAQs by matching a user's question to the
most similar known FAQ using NLP preprocessing (NLTK) and TF-IDF cosine
similarity (scikit-learn), with a simple Streamlit chat UI.

## Features

- 20 curated Python Q&A pairs in `faqs.json`.
- Text preprocessing: lowercasing, punctuation stripping, tokenization,
  stopword removal, lemmatization (NLTK).
- Question matching via TF-IDF vectorization + cosine similarity
  (scikit-learn).
- Falls back to a "no good match" response when similarity is below a
  threshold, instead of forcing a wrong answer.
- Simple chat UI built with `st.chat_message` / `st.chat_input`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

NLTK data (punkt, stopwords, wordnet) downloads automatically on first run.

## Run

**Chat UI:**

```bash
streamlit run app.py
```

**Command-line version:**

```bash
python chatbot.py
```

## How matching works

1. Both the FAQ questions and the user's question are preprocessed
   (`chatbot.preprocess`): lowercased, punctuation removed, tokenized,
   stopwords dropped, and lemmatized.
2. All FAQ questions are vectorized with TF-IDF at startup.
3. The user's question is vectorized with the same vectorizer, and cosine
   similarity is computed against every FAQ question.
4. The highest-scoring FAQ's answer is returned, unless the best score is
   below `similarity_threshold` (default `0.2`), in which case a fallback
   message is shown.

## Project structure

```
CodeAlpha_FAQChatbot/
├── app.py            # Streamlit chat UI
├── chatbot.py         # FAQBot class: preprocessing + matching (+ CLI demo)
├── faqs.json          # FAQ question/answer pairs
├── requirements.txt
└── README.md
```

## Customizing

Edit `faqs.json` to use your own topic/product FAQs — any list of
`{"question": ..., "answer": ...}` objects works.
