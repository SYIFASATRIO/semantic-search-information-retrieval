import re
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------
st.set_page_config(
    page_title="Technology Information Retrieval",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 Technology Information Retrieval System")
st.caption("Modern Information Retrieval — TF-IDF, BM25, Semantic Search, dan Hybrid Search")
st.markdown(
    "Masukkan kata kunci atau pertanyaan tentang teknologi. "
    "Sistem akan mengambil lima dokumen paling relevan dari koleksi artikel."
)

DATA_PATH = Path(__file__).parent / "dataset_teknologi_processed.csv"
TOP_K = 5
RRF_K = 60

# ------------------------------------------------------------
# Preprocessing mengikuti pendekatan notebook
# ------------------------------------------------------------
stemmer = PorterStemmer()
stopwords = set(ENGLISH_STOP_WORDS)
stopwords.discard("not")
stopwords.discard("no")
stopwords.discard("nor")

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = re.findall(r"[a-z]+", text)
    tokens = [t for t in tokens if t not in stopwords and len(t) > 1]
    return [stemmer.stem(t) for t in tokens]

def make_snippet(text, max_chars=280):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text[:max_chars] + ("..." if len(text) > max_chars else "")

# ------------------------------------------------------------
# Memuat dataset dan membangun indeks (cache agar tidak berulang)
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat dataset dan membangun indeks pencarian...")
def load_system():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset tidak ditemukan. Pastikan dataset_teknologi_processed.csv "
            "berada satu folder dengan app.py."
        )

    data = pd.read_csv(DATA_PATH)
    required = {"doc_id", "title", "body"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Kolom dataset tidak lengkap: {sorted(missing)}")

    data = data.fillna("")
    if "category" not in data.columns:
        data["category"] = "TECH"

    data["full_text"] = (
        data["title"].astype(str) + " " + data["body"].astype(str)
    )
    data["tokens"] = data["full_text"].apply(preprocess)
    data["processed_text"] = data["tokens"].apply(lambda x: " ".join(x))

    # TF-IDF index
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False
    )
    tfidf_matrix = vectorizer.fit_transform(data["processed_text"])

    # BM25 index
    token_lists = data["tokens"].tolist()
    doc_tf = [Counter(tokens) for tokens in token_lists]
    doc_lengths = np.array([len(tokens) for tokens in token_lists], dtype=float)
    avgdl = float(doc_lengths.mean()) if len(doc_lengths) else 0.0
    n_docs = len(data)
    df_terms = Counter()
    for tokens in token_lists:
        df_terms.update(set(tokens))

    # Semantic embeddings
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        data["full_text"].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return data, vectorizer, tfidf_matrix, doc_tf, doc_lengths, avgdl, n_docs, df_terms, model, embeddings

try:
    (df, tfidf_vectorizer, tfidf_matrix, doc_tf, doc_lengths,
     avgdl, n_docs, df_terms, semantic_model, doc_embeddings) = load_system()
except Exception as exc:
    st.error(f"Gagal menyiapkan sistem: {exc}")
    st.stop()

# ------------------------------------------------------------
# Metode pencarian
# ------------------------------------------------------------
def format_results(indices, scores, score_name="score"):
    rows = []
    for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
        doc = df.iloc[int(idx)]
        rows.append({
            "Peringkat": rank,
            "doc_id": doc["doc_id"],
            "Judul": doc["title"],
            "Kategori": doc["category"],
            score_name: float(score),
            "Snippet": make_snippet(doc["body"])
        })
    return pd.DataFrame(rows)

def search_tfidf(query, top_k=TOP_K):
    q_tokens = preprocess(query)
    if not q_tokens:
        return pd.DataFrame()
    q_vector = tfidf_vectorizer.transform([" ".join(q_tokens)])
    scores = cosine_similarity(q_vector, tfidf_matrix)[0]
    indices = np.argsort(scores)[::-1]
    indices = [i for i in indices if scores[i] > 0][:top_k]
    return format_results(indices, [scores[i] for i in indices])

def search_bm25(query, top_k=TOP_K):
    q_tokens = preprocess(query)
    if not q_tokens or avgdl == 0:
        return pd.DataFrame()

    k1, b = 1.2, 0.75
    scores = np.zeros(n_docs, dtype=float)
    for i, tf_counter in enumerate(doc_tf):
        dl = doc_lengths[i]
        for term in set(q_tokens):
            tf = tf_counter.get(term, 0)
            if tf == 0:
                continue
            df_value = df_terms.get(term, 0)
            idf = math.log(1 + (n_docs - df_value + 0.5) / (df_value + 0.5))
            denominator = tf + k1 * (1 - b + b * dl / avgdl)
            scores[i] += idf * (tf * (k1 + 1)) / denominator

    indices = np.argsort(scores)[::-1]
    indices = [i for i in indices if scores[i] > 0][:top_k]
    return format_results(indices, [scores[i] for i in indices])

def search_semantic(query, top_k=TOP_K):
    query_embedding = semantic_model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    )
    scores = cosine_similarity(query_embedding, doc_embeddings)[0]
    indices = np.argsort(scores)[::-1][:top_k]
    return format_results(indices, [scores[i] for i in indices])

def search_hybrid(query, top_k=TOP_K):
    bm25 = search_bm25(query, top_k=top_k).reset_index(drop=True)
    semantic = search_semantic(query, top_k=top_k).reset_index(drop=True)

    if bm25.empty and semantic.empty:
        return pd.DataFrame()

    bm25_rank = {doc_id: rank for rank, doc_id in enumerate(bm25["doc_id"], 1)}
    semantic_rank = {doc_id: rank for rank, doc_id in enumerate(semantic["doc_id"], 1)}
    all_docs = set(bm25_rank) | set(semantic_rank)

    metadata = pd.concat([bm25, semantic]).drop_duplicates("doc_id").set_index("doc_id")
    fused = []
    for doc_id in all_docs:
        rb = bm25_rank.get(doc_id, 1000)
        rs = semantic_rank.get(doc_id, 1000)
        fused.append((doc_id, 1 / (RRF_K + rb) + 1 / (RRF_K + rs)))

    fused.sort(key=lambda x: x[1], reverse=True)
    rows = []
    for rank, (doc_id, score) in enumerate(fused[:top_k], 1):
        item = metadata.loc[doc_id]
        rows.append({
            "Peringkat": rank,
            "doc_id": doc_id,
            "Judul": item["Judul"],
            "Kategori": item["Kategori"],
            "RRF Score": score,
            "Snippet": item["Snippet"]
        })
    return pd.DataFrame(rows)

# ------------------------------------------------------------
# Antarmuka
# ------------------------------------------------------------
left, right = st.columns([3, 1])
with left:
    query = st.text_input(
        "Masukkan query pencarian",
        placeholder="Contoh: artificial intelligence and modern technology"
    )
with right:
    method = st.selectbox(
        "Metode pencarian",
        ["Semantic Search", "TF-IDF", "BM25", "Hybrid Search"]
    )

search_clicked = st.button("🔍 Cari Dokumen", type="primary", use_container_width=False)

st.divider()
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Jumlah Dokumen", f"{len(df):,}")
metric2.metric("Metode", method)
metric3.metric("Hasil Maksimal", str(TOP_K))

if search_clicked:
    if not query.strip():
        st.warning("Masukkan query terlebih dahulu.")
    else:
        with st.spinner("Sedang mencari dokumen yang relevan..."):
            if method == "Semantic Search":
                results = search_semantic(query)
                score_col = "score"
            elif method == "TF-IDF":
                results = search_tfidf(query)
                score_col = "score"
            elif method == "BM25":
                results = search_bm25(query)
                score_col = "score"
            else:
                results = search_hybrid(query)
                score_col = "RRF Score"

        st.subheader("Hasil Pencarian — Top 5")
        if results.empty:
            st.info("Tidak ditemukan dokumen yang cocok dengan query tersebut.")
        else:
            for _, row in results.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{int(row['Peringkat'])}. {row['Judul']}**")
                    st.caption(
                        f"Document ID: {row['doc_id']}  |  "
                        f"Kategori: {row['Kategori']}  |  "
                        f"{score_col}: {row[score_col]:.6f}"
                    )
                    st.write(row["Snippet"])

            with st.expander("Lihat tabel hasil"):
                st.dataframe(results, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Catatan: skor merupakan nilai pemeringkatan dari masing-masing metode, "
    "bukan probabilitas relevansi."
)
