import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


# ----------------- ENV SETUP -----------------
load_dotenv()
client = InferenceClient(api_key=os.getenv("HF_TOKEN"))


# ----------------- CONFIG -----------------
st.set_page_config(page_title="Local RAG", layout="wide")


# ----------------- SIDEBAR (Hyperparameters in AI systems)-----------------
st.sidebar.title("Settings")
alpha = st.sidebar.slider(
    "Hybrid Search Balance (Keyword vs Vector, Default)", 0.0, 1.0, 0.5
)
top_k = st.sidebar.slider("Top K Results", 1, 10, 5)

st.sidebar.success("Using HuggingFace API")


# ----------------- DARK UI -----------------
st.markdown(
    """
    <style>
    body {
        background-color: #F7F7FB;
        color: #333333;
    }

    .card {
        background-color: #E6E6FA;  /* lavender */
        padding: 15px;
        border-radius: 12px;
        margin-bottom: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }

    .score {
        color: #6CA6CD;  /* soft blue */
    }

    /* Optional: pastel headers */
    h1, h2, h3 {
        color: #5A5A89;
    }

    /* Optional: input box styling */
    input, textarea {
        background-color: #FFF0F5;  /* lavender blush */
        color: #333333;
        border-radius: 8px;
        border: 1px solid #E0D7F5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------- TITLE -----------------
st.title("Local RAG")
st.write(
    "Compare retrieval strategies with real vector DB + LLM."
)

query = st.text_input(
    "Enter your query:",
    "What specific industry regulations (like HIPAA or HITECH) "
    "should influence mobile policy decisions?",
)


# ----------------- SAMPLE DATA -----------------
# tiny in memory docs
docs = [
    "HIPAA ensures patient data privacy and security.",
    "HITECH strengthens enforcement of health information rules.",
    "Mobile apps can introduce enterprise security risks.",
    "Healthcare compliance is critical for mobile policy decisions.",
    "Data encryption is required for sensitive information.",
    "RAG stands for Retrieval Augmented Generation",
]


# ----------------- QDRANT SETUP -----------------
@st.cache_resource
def init_qdrant():
    return QdrantClient(":memory:")


qdrant = init_qdrant()
collection_name = "rag_demo"

if st.checkbox("Show Vector DB"):
    points = qdrant.scroll(
        collection_name,
        limit=10,
        with_vectors=True
    )[0]

    for p in points:
        st.write({
            "id": p.id,
            "text": p.payload["text"],
            "vector_sample": p.vector[:5]  # first 5 values
        })

# ----------------- MODEL LOADING -----------------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    return embed_model, reranker


embed_model, reranker = load_models()

show_embeddings = st.button("Show Embeddings")
doc_vectors = embed_model.encode(docs)
batch_size = st.slider("Embedding Docs Batch Size", 1, 20, 5)
if show_embeddings:
    st.subheader("Embedding Viewer")

    total = len(doc_vectors)

    for i in range(0, total, batch_size):
        batch = doc_vectors[i:i+batch_size]

        st.markdown(f"### Batch {i//batch_size + 1}")

        for j, vec in enumerate(batch):
            idx = i + j

            # Handle numpy/list safely
            if hasattr(vec, "tolist"):
                vec = vec.tolist()

            st.write(f"Doc {idx}")
            st.write("Preview:", vec[:5])  # first 5 values
            st.write("Length:", len(vec))

        st.divider()

# ----------------- COLLECTION SETUP -----------------
collections = [c.name for c in qdrant.get_collections().collections]

if collection_name not in collections: # Sometimes state is not preserved properly across reruns, so try is needed
    qdrant.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE,
        ),
    )
    vectors = embed_model.encode(docs)
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=v.tolist(),
            payload={"text": d},
        )
        for d, v in zip(docs, vectors)
    ]

    qdrant.upsert(
        collection_name=collection_name,
        points=points,
    )


# ----------------- BM25 (Keyword search)-----------------
tokenized_docs = [doc.split() for doc in docs]
bm25 = BM25Okapi(tokenized_docs)


# ----------------- FUNCTIONS -----------------
def bm25_search(user_query):
    scores = bm25.get_scores(user_query.split())
    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return [
        {"text": d, "score": float(s)}
        for d, s in ranked
    ]


def vector_search(user_query):
    q_vec = embed_model.encode(user_query).tolist()
    collection_info = qdrant.get_collection(collection_name)
    hits = qdrant.search(
        collection_name,
        query_vector=q_vec,
        limit=top_k,
    )

    return [
        {"text": h.payload["text"], "score": h.score}
        for h in hits
    ]


def hybrid_search(user_query):
    bm25_res = bm25_search(user_query)
    vector_res = vector_search(user_query)

    combined = {}

    for res in bm25_res:
        combined[res["text"]] = alpha * res["score"]

    for res in vector_res:
        combined[res["text"]] = combined.get(
            res["text"], 0
        ) + (1 - alpha) * res["score"]

    ranked = sorted(
        combined.items(),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return [
        {"text": d, "score": s}
        for d, s in ranked
    ]


def rerank(user_query, docs_list):
    pairs = [[user_query, d["text"]] for d in docs_list]
    scores = reranker.predict(pairs)

    reranked = sorted(
        zip(docs_list, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {"text": d["text"], "score": float(s)}
        for d, s in reranked
    ]


def call_llm(context, user_query):
    try:
        response = client.chat.completions.create(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only using the provided context. "
                        "Be concise."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question:\n{user_query}"
                    ),
                },
            ],
            max_tokens=200,
            temperature=0.4,
        )

        return response.choices[0].message.content

    except Exception as err:
        return f"⚠️ LLM Error: {err}"


# ----------------- EXECUTION -----------------
if query:
    with st.spinner("Processing..."):
        bm25_res = bm25_search(query)
        vector_res = vector_search(query)
        hybrid_res = hybrid_search(query)
        reranked_res = rerank(query, hybrid_res)

    col1, col2, col3, col4 = st.columns(4)

    def render(column, title, data):
        with column:
            st.markdown(f"### {title}")
            for i, item in enumerate(data):
                st.markdown(
                    f"<div class='card'>"
                    f"<b>#{i+1} Score: "
                    f"<span class='score'>"
                    f"{round(item['score'], 4)}"
                    f"</span></b><br>"
                    f"{item['text']}</div>",
                    unsafe_allow_html=True,
                )

    render(col1, "BM25 (Keyword)", bm25_res)
    render(col2, "Vector (Semantic)", vector_res)
    render(col3, "Hybrid", hybrid_res)
    render(col4, "Re-Ranked (AI)", reranked_res)

    # ----------- FINAL ANSWER -----------
    st.markdown("---")
    st.subheader("Final LLM Answer")

    context = "\n".join(
        [r["text"] for r in reranked_res[:3]]
    )
    answer = call_llm(context, query)

    st.markdown(
        f"<div class='card'>{answer}</div>",
        unsafe_allow_html=True,
    )
