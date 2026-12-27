"""Optional local semantic retrieval. Only the public corpus is cached."""

import streamlit as st

from database import setting


@st.cache_resource(show_spinner=False)
def corpus():
    import faiss
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    limit = min(50000, max(1, int(setting("MEDICHAT_REFERENCE_TARGET", 25000))))
    docs = []
    for dataset, config, fields in [
        ("qiaojin/PubMedQA", "pqa_artificial", ("question", "long_answer")),
        ("BinKhoaLe1812/MedDialog-EN-100k", None, ("input", "output")),
    ]:
        try:
            data = load_dataset(dataset, config, split="train", streaming=True)
            for row in data.take((limit + 1) // 2):
                title, body = (str(row.get(f) or "").strip() for f in fields)
                if title and body:
                    docs.append((dataset, title[:300], body[:1300]))
        except Exception:
            continue
    if not docs:
        raise RuntimeError("No reference data")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([d[1] + " " + d[2] for d in docs], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return model, index, docs


def search(question):
    try:
        model, index, docs = corpus()
        scores, indices = index.search(
            model.encode([question], normalize_embeddings=True), min(3, len(docs))
        )
        return [docs[i] for i, s in zip(indices[0], scores[0]) if i >= 0 and s >= 0.45]
    except Exception:
        return None
