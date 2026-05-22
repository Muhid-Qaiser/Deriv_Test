import os
import re
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate

app = FastAPI()

EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct" 

print("Loading Embedding and LLM Models... Please wait.")
Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL, trust_remote_code=True)
try:
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, trust_remote_code=True)
    hf_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0.1, do_sample=True, return_full_text=False)
    llm = HuggingFacePipeline(pipeline=hf_pipe)
except Exception as e:
    print(f"Error loading models: {e}")
    llm = None

db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("rag_kb")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
# Build index directly from vector store
index = VectorStoreIndex.from_vector_store(vector_store)
retriever = index.as_retriever(similarity_top_k=3)

generate_prompt_tmpl = PromptTemplate.from_template(
    """You are a strict answering assistant.
Read the following Context carefully. If it does not contain enough information to answer the Query, you MUST reply with EXACTLY this phrase and nothing else (no explanation): "not sufficient information in database."
If it does contain the answer, you must answer using ONLY the provided context. Use logical reasoning if the answer can be inferred (such as a timeframe being outside the accepted range mentioned in the text).
At the end of every sentence you write, you MUST cite the source using the EXACT format: [doc_title §chunk_id].

Context:
{context}

Query: {query}

Answer:"""
)

if llm:
    generate_chain = generate_prompt_tmpl | llm

class AnswerRequest(BaseModel):
    question: str

@app.post("/answer")
def answer_query(req: AnswerRequest):
    if not llm:
        return {"error": "Models not loaded."}
        
    retrieved_nodes = retriever.retrieve(req.question)
    top_k = []
    for r_node in retrieved_nodes:
        score = r_node.score if r_node.score is not None else 0.0
        top_k.append({
            "chunk_id": r_node.metadata.get("chunk_id", ""),
            "doc_title": r_node.metadata.get("doc_title", ""),
            "score": score,
            "text": r_node.text
        })
    
    valid_chunks = [c for c in top_k if c["score"] >= 0.2]
    
    if not valid_chunks:
        return {
            "answer_label": "insufficient_context",
            "answer": "not sufficient information in database.",
            "citations": []
        }
        
    context_block = "\n\n".join(
        f"Source: [{c['doc_title']} §{c['chunk_id']}]\nContent: {c['text']}"
        for c in valid_chunks
    )
    answer = generate_chain.invoke({"context": context_block, "query": req.question})
    
    citations = []
    citation_matches = re.finditer(r'\[(.*?)§(chunk_\d+)\]', answer)
    for match in citation_matches:
        full_citation = match.group(0)
        if full_citation not in citations:
            citations.append(full_citation)
            
    answer_label = "grounded_answer" if answer != "not sufficient information in database." else "insufficient_context"
    
    return {
        "answer_label": answer_label,
        "answer": answer,
        "citations": citations
    }

if __name__ == "__main__":
    print("Starting API Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
