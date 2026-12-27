"""Optional local semantic retrieval. Only the public corpus is cached."""

import re

import streamlit as st

from database import setting


@st.cache_resource(show_spinner=False)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def related_history(query, questions, semantic=False):
    """Rank self-reports locally without caching patient text or embeddings."""
    questions = list(
        dict.fromkeys(q.strip()[:500] for q in questions if q and q.strip())
    )[:80]
    if not questions:
        return []
    if semantic:
        try:
            vectors = encoder().encode([query, *questions], normalize_embeddings=True)
            matches = sorted(zip(vectors[1:] @ vectors[0], questions), reverse=True)
            return [q for score, q in matches if score >= 0.50][:3]
        except Exception:
            pass

    def terms(text):
        return set(re.findall(r"\w{4,}", text.casefold())) - set(
            "have been that with this from what should could about would does when your tell help please which some there want doctor more before bring mention".split()
        )

    keywords = terms(query)
    ranked = sorted(questions, key=lambda q: len(terms(q) & keywords), reverse=True)
    return [q for q in ranked if terms(q) & keywords][:3]


@st.cache_resource(show_spinner=False)
def corpus():
    import faiss
    from datasets import load_dataset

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
    model = encoder()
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
