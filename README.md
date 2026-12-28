# Technology Information Retrieval System

## Tugas 3 – Modern Information Retrieval

Proyek ini merupakan implementasi sistem temu kembali informasi menggunakan pendekatan pencarian klasik dan modern.

### Dataset
- Jumlah dokumen: 501 dokumen teknologi.
- Jumlah query pengujian: 10.
- Jumlah data ground truth: 186.

### Metode Pencarian
1. TF-IDF
2. BM25
3. Semantic Search menggunakan Sentence Transformers (`all-MiniLM-L6-v2`)
4. Hybrid Search menggunakan Reciprocal Rank Fusion (RRF)

### Evaluasi
Evaluasi menggunakan:
- Precision@5
- Recall@5
- MRR@5
- MAP@5

### Prototype
https://f4a58d9cbc443c1015.gradio.live/

### Notebook
Tugas_3_Semantic_Search.ipynb

### Teknologi
- Python
- Google Colab
- Pandas
- Scikit-learn
- Sentence Transformers
- Gradio
