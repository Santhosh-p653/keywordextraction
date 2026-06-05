import spacy
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Load models once (important for performance)
nlp = spacy.load("en_core_web_sm")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_candidates(text):
    doc = nlp(text)
    candidates = set()

    for chunk in doc.noun_chunks:
        phrase = chunk.text.lower().strip()
        if len(phrase) > 2:
            candidates.add(phrase)

    for token in doc:
        if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop:
            candidates.add(token.text.lower())

    return list(candidates)


def tfidf_rank(text, candidates):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform([text])

    features = vectorizer.get_feature_names_out()
    scores = X.toarray()[0]
    score_map = dict(zip(features, scores))

    return sorted(
        [(c, score_map.get(c, 0)) for c in candidates],
        key=lambda x: x[1],
        reverse=True
    )


def extract_keywords(text, top_k=5):
    if not text.strip():
        return []

    candidates = get_candidates(text)
    if not candidates:
        return []

    ranked = tfidf_rank(text, candidates)

    candidate_embeddings = embed_model.encode([c for c, _ in ranked])
    text_embedding = embed_model.encode([text])

    similarities = cosine_similarity(text_embedding, candidate_embeddings)[0]

    scored = [
        (c, tfidf, sim)
        for (c, tfidf), sim in zip(ranked, similarities)
    ]

    final_ranked = sorted(scored, key=lambda x: x[2] + x[1] * 0.1, reverse=True)

    return [c for c, _, _ in final_ranked[:top_k]]


# ---------------- GRADIO UI ---------------- #

def run(text, top_k):
    return extract_keywords(text, top_k)


iface = gr.Interface(
    fn=run,
    inputs=[
        gr.Textbox(lines=8, label="Enter Text"),
        gr.Slider(1, 15, value=5, step=1, label="Top K")
    ],
    outputs=gr.JSON(label="Extracted Keywords"),
    title="Hybrid Keyword Extraction System",
    description="spaCy + TF-IDF + Sentence-BERT ranking system"
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
