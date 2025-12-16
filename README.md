# Task 4 – arXiv Expert Domain Chatbot (Computer Science)

This project implements an expert chatbot capable of answering advanced
computer science research queries using a subset of the arXiv dataset.

The system retrieves relevant research papers and generates concise
summaries using open-source NLP models.

## Features
- Computer Science research paper search
- Abstract-based retrieval using TF-IDF
- Transformer-based summarization
- Streamlit user interface

## Dataset
A processed subset of arXiv Computer Science papers extracted from:
https://www.kaggle.com/datasets/Cornell-University/arxiv

## Tech Stack
- Python
- Streamlit
- Scikit-learn
- Hugging Face Transformers

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
