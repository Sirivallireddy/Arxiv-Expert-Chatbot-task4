import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

# Load dataset
data = pd.read_csv("data/arxiv_cs_sample.csv")

# Vectorize abstracts
vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(data["abstract"])

# Load summarization model (open-source)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

st.title("arXiv Expert Chatbot (Computer Science)")

query = st.text_input("Ask a computer science research question")

if st.button("Search"):
    if query.strip():
        query_vec = vectorizer.transform([query])
        scores = cosine_similarity(query_vec, doc_vectors)
        best_idx = scores.argmax()

        st.subheader("📄 Paper Title")
        st.write(data.iloc[best_idx]["title"])

        st.subheader("🧠 Summary")
        summary = summarizer(
            data.iloc[best_idx]["abstract"],
            max_length=120,
            min_length=60,
            do_sample=False
        )
        st.write(summary[0]["summary_text"])
