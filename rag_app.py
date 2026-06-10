
import streamlit as st
import pickle
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from transformers import pipeline

st.set_page_config(page_title="RAG System", layout="wide")
st.title("📚 RAG with FAISS + BM25")

@st.cache_resource
def load():
    faiss_index = faiss.read_index("faiss_index.bin")
    with open("bm25_index.pkl","rb") as f:
        bm25 = pickle.load(f)
    with open("chunks.pkl","rb") as f:
        chunks = pickle.load(f)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    generator = pipeline("text2text-generation", model="google/flan-t5-small", max_new_tokens=100)
    return faiss_index, bm25, chunks, model, generator

faiss_index, bm25, chunks, model, generator = load()

def tokenize(t):
    return re.findall(r'\w+', t.lower())

def hybrid_search(q, k=3):
    qv = model.encode([q])
    d, idx = faiss_index.search(qv.astype('float32'), k)
    tokq = tokenize(q)
    scores = bm25.get_scores(tokq)
    bm_idx = np.argsort(scores)[::-1][:k]
    comb = {}
    for i,ix in enumerate(idx[0]): comb[ix] = comb.get(ix,0)+1/(i+1)
    for i,ix in enumerate(bm_idx): comb[ix] = comb.get(ix,0)+1/(i+1)
    sorted_ix = sorted(comb, key=comb.get, reverse=True)[:k]
    return [(ix, chunks[ix]) for ix in sorted_ix]

def rag_answer(q):
    retrieved = hybrid_search(q)
    context = "\n".join([c for _,c in retrieved])
    prompt = f"Answer based only on context.\nContext: {context}\nQuestion: {q}\nAnswer:"
    ans = generator(prompt)[0]['generated_text']
    return ans, retrieved

query = st.text_area("Your question:")
if st.button("Ask"):
    answer, src = rag_answer(query)
    st.write("**Answer:**", answer)
    with st.expander("Sources"):
        for i,(_,s) in enumerate(src):
            st.write(f"{i+1}. {s[:300]}...")
