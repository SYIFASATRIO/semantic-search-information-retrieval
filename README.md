# 🔎 Technology Information Retrieval System

### Tugas 3 — Modern Information Retrieval

An implementation of a Technology Information Retrieval System using classical and modern information retrieval approaches, including TF-IDF, BM25, Semantic Search, and Hybrid Search.

**Live Demo:** [Open Technology Information Retrieval System](https://semantic-search-information-retrieval-s2gbxvuppzvrjjghgkgpy9.streamlit.app/)

**GitHub Repository:** [semantic-search-information-retrieval](https://github.com/SYIFASATRIO/semantic-search-information-retrieval)

---

## 📌 Project Overview

This project implements an information retrieval system designed to search technology-related documents using different retrieval approaches.

The system compares traditional keyword-based retrieval methods with semantic retrieval using Sentence Transformers. It also implements Hybrid Search to combine BM25 and Semantic Search rankings through Reciprocal Rank Fusion (RRF).

The main objective is to examine how different retrieval methods rank relevant documents based on a user's query.

## ✨ Features

- **TF-IDF:** Retrieves documents based on term frequency and inverse document frequency.
- **BM25:** Uses a probabilistic ranking approach for keyword-based retrieval.
- **Semantic Search:** Uses Sentence Transformers to represent queries and documents as embeddings.
- **Hybrid Search:** Combines BM25 and Semantic Search rankings using Reciprocal Rank Fusion (RRF).
- **Interactive Web Application:** Search technology-related documents through a Streamlit interface.
- **Top-5 Results:** Displays the five highest-ranked documents, including document ID, title, score, and snippet.

## 📚 Dataset

The project uses a processed collection of technology-related articles.

| Dataset Information | Description |
|---|---|
| Total documents | 501 |
| Document category | Technology |
| Ground truth queries | 10 |
| Query-document candidates | 186 |
| Relevance labels | 0 and 1 |

The dataset contains document identifiers, titles, article bodies, categories, and processed text.

**Ground Truth:** The relevance labels were initially assisted by a heuristic/model-assisted process. They should be interpreted as an assisted evaluation reference rather than a fully independent human-judged benchmark.

## ⚙️ Retrieval Methods

### 1. TF-IDF

Uses term frequency and inverse document frequency to calculate document relevance based on query terms.

### 2. BM25

A probabilistic retrieval function that considers term frequency, inverse document frequency, and document length normalization.

### 3. Semantic Search

Uses the `all-MiniLM-L6-v2` Sentence Transformer model to generate vector embeddings for queries and documents. Cosine similarity is used to rank documents based on their vector representations.

### 4. Hybrid Search

Combines BM25 and Semantic Search rankings using Reciprocal Rank Fusion.

The RRF formula:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:
- \(d\) = retrieved document
- \(R\) = retrieval methods
- \(k\) = ranking constant (60)
- \(rank_r(d)\) = document rank from a retrieval method

## 📊 Evaluation Results

The retrieval methods were evaluated using four metrics with K = 5.

| Method | Precision@5 | Recall@5 | MRR@5 | MAP@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.8400 | 0.3463 | 0.9250 | 0.7970 |
| Hybrid Search | 0.8600 | 0.3663 | 0.9500 | 0.8240 |
| Semantic Search | 0.9200 | 0.3974 | 0.9000 | 0.8540 |
| TF-IDF | 0.8200 | 0.3219 | 1.0000 | 0.8200 |

### Evaluation Summary

- Semantic Search achieved the highest Precision@5, Recall@5, and MAP@5.
- TF-IDF achieved the highest MRR@5.
- Hybrid Search improved all four evaluation metrics compared with BM25.
- The results show that different retrieval methods can produce different ranking behaviors.

*Note: Evaluation results are based on the available candidate-based ground truth labels, not an exhaustive human-judged relevance collection for all documents.*

## 🖥️ Technology Stack

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- NLTK
- Streamlit

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/SYIFASATRIO/semantic-search-information-retrieval.git
cd semantic-search-information-retrieval
```

### 2. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate the environment:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

The Sentence Transformer model will be downloaded when the application initializes for the first time.

## 🌐 Live Application

The deployed application is hosted using Streamlit Community Cloud.

**Access the application here:**

https://semantic-search-information-retrieval-s2gbxvuppzvrjjghgkgpy9.streamlit.app/

Users can enter a technology-related query, select a retrieval method, and view the Top-5 retrieved documents.

## 📁 Repository Structure

```text
semantic-search-information-retrieval/
│
├── app.py
├── requirements.txt
├── dataset_teknologi_processed.csv
├── TUGAS_3_SEMANTIC_SEARCH.ipynb
└── README.md
```

## 👨‍💻 Author

**SYIFASATRIO**

Project: Tugas 3 — Modern Information Retrieval

Topic: Semantic Search and Information Retrieval System

---

*Developed as an academic project to explore and compare classical and modern information retrieval techniques.*
