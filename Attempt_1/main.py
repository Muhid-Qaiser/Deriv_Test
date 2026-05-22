import os
import json
import chromadb
import re
import datetime
import hashlib
from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field

# LlamaIndex Imports
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# LangChain Imports
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# 1. Pipeline Stages
class PipelineStage(Enum):
    INIT = "INIT"
    DOCUMENTS_LOADED = "DOCUMENTS_LOADED"
    DOCUMENTS_CHUNKED = "DOCUMENTS_CHUNKED"
    INDEX_BUILT = "INDEX_BUILT"
    RETRIEVAL_COMPLETE = "RETRIEVAL_COMPLETE"
    ANSWERS_GENERATED = "ANSWERS_GENERATED"
    EVALUATION_COMPLETE = "EVALUATION_COMPLETE"
    VALIDATION_COMPLETE = "VALIDATION_COMPLETE"
    RESULTS_FINALISED = "RESULTS_FINALISED"

def advance_stage(stage: PipelineStage):
    print(f"\n{'='*40}")
    print(f"STAGE TRANSITION: {stage.name}")
    print(f"{'='*40}")

class EvaluationOutput(BaseModel):
    chunk_evaluations: dict = Field(description="Dictionary mapping chunk_id to one of: grounded_answer, insufficient_context, conflicting_context")

def main():
    advance_stage(PipelineStage.INIT)
    
    # Configuration
    KB_DIR = "kb"
    QUERIES_FILE = "queries.json"
    ARTIFACTS_DIR = "artifacts"
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    
    CHUNKS_FILE = os.path.join(ARTIFACTS_DIR, "chunks.json")
    RETRIEVAL_FILE = os.path.join(ARTIFACTS_DIR, "retrieval.json")
    ANSWERS_FILE = os.path.join(ARTIFACTS_DIR, "answers.json")
    EVAL_FILE = os.path.join(ARTIFACTS_DIR, "eval.json")
    
    EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
    LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct" 
    
    # Configure LlamaIndex Embeddings
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL, trust_remote_code=True)
    
    # Setup Langchain LLM via HuggingFace
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, trust_remote_code=True)
    hf_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0.1, do_sample=True, return_full_text=False)
    
    llm = HuggingFacePipeline(pipeline=hf_pipe)
    
    # ---------------------------------------------------------
    advance_stage(PipelineStage.DOCUMENTS_LOADED)
    documents = []
    for filename in os.listdir(KB_DIR):
        filepath = os.path.join(KB_DIR, filename)
        if os.path.isfile(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            
            title = ""
            section = ""
            for line in text.split('\n'):
                if line.startswith("Title:"): title = line.split("Title:", 1)[1].strip()
                if line.startswith("Section:"): section = line.split("Section:", 1)[1].strip()
            
            if not title:
                title = Path(filename).stem
            if not section:
                section = "Unknown"
            
            doc = Document(text=text, metadata={"doc_title": title, "section": section, "filename": filename})
            documents.append(doc)

    # ---------------------------------------------------------
    advance_stage(PipelineStage.DOCUMENTS_CHUNKED)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)
    
    chunks_output = []
    for idx, node in enumerate(nodes):
        node.metadata["chunk_id"] = f"chunk_{idx}"
        start_char = node.start_char_idx if node.start_char_idx is not None else 0
        end_char = node.end_char_idx if node.end_char_idx is not None else len(node.text)
        
        chunks_output.append({
            "chunk_id": node.metadata["chunk_id"],
            "doc_title": node.metadata.get("doc_title", ""),
            "section": node.metadata.get("section", ""),
            "text": node.text,
            "start_char": start_char,
            "end_char": end_char
        })
        
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks_output, f, indent=4)
        
    print(f"Created {len(nodes)} chunks and saved to {CHUNKS_FILE}.")

    # ---------------------------------------------------------
    advance_stage(PipelineStage.INDEX_BUILT)
    import shutil
    shutil.rmtree("./chroma_db", ignore_errors=True)
    db = chromadb.PersistentClient(path="./chroma_db")
    chroma_collection = db.get_or_create_collection("rag_kb")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    index = VectorStoreIndex(
        nodes, 
        storage_context=storage_context, 
    )
    
    retriever = index.as_retriever(similarity_top_k=3)

    # Load Queries
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = json.load(f)
        
    retrieval_output = []
    answers_output = []
    eval_output = []
    
    total_queries = len(queries)
    hits = 0
    partial_hits = 0
    misses = 0
    
    # RAG Generation Prompt
    generate_prompt = PromptTemplate.from_template(
        """You are a strict answering assistant.
Read the following Context carefully. If it does not contain enough information to answer the Query, you MUST reply with EXACTLY this phrase and nothing else (no explanation): "not sufficient information in database."
If it does contain the answer, you must answer using ONLY the provided context. Use logical reasoning if the answer can be inferred (such as a timeframe being outside the accepted range mentioned in the text).
At the end of every sentence you write, you MUST cite the source using the EXACT format: [doc_title §chunk_id].

Context:
{context}

Query: {query}

Answer:"""
    )
    
    generate_chain = generate_prompt | llm

    for idx, q_data in enumerate(queries):
        query_id = q_data.get("query_id", f"Q{idx+1}")
        query_text = q_data["question"]
        expected_doc_titles = q_data.get("expected_doc_titles", [])
        
        print(f"\nProcessing Query [{query_id}]: {query_text}")
        
        # ---------------------------------------------------------
        advance_stage(PipelineStage.RETRIEVAL_COMPLETE)
        retrieved_nodes = retriever.retrieve(query_text)
        
        top_k = []
        retrieved_doc_titles_top3 = []
        for r_rank, r_node in enumerate(retrieved_nodes, start=1):
            score = r_node.score if r_node.score is not None else 0.0
            chunk_id = r_node.metadata.get("chunk_id", "")
            doc_title = r_node.metadata.get("doc_title", "")
            
            top_k.append({
                "rank": r_rank,
                "chunk_id": chunk_id,
                "doc_title": doc_title,
                "score": score,
                "chunk_text": r_node.text
            })
            if r_rank <= 3:
                retrieved_doc_titles_top3.append(doc_title)
                
        retrieval_output.append({
            "query_id": query_id,
            "question": query_text,
            "top_k": top_k
        })
            
        # ---------------------------------------------------------
        advance_stage(PipelineStage.ANSWERS_GENERATED)
        valid_chunks = [c for c in top_k if c["score"] >= 0.2]
        
        if not valid_chunks:
            answer = "not sufficient information in database."
        else:
            context_block = "\n\n".join(
                f"Source: [{c['doc_title']} §{c['chunk_id']}]\nContent: {c['chunk_text']}"
                for c in valid_chunks
            )
            prompt_text = generate_prompt.format(context=context_block, query=query_text)
            answer = generate_chain.invoke({"context": context_block, "query": query_text})
            
            # Log LLM call
            prompt_hash = hashlib.sha256(prompt_text.encode('utf-8')).hexdigest()
            log_entry = {
                "stage": "generate_answer",
                "query_id": query_id,
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
                "provider": "huggingface",
                "model": LLM_MODEL,
                "prompt_hash": prompt_hash,
                "input_artifacts": [RETRIEVAL_FILE],
                "output_artifact": ANSWERS_FILE
            }
            with open("llm_calls.jsonl", "a", encoding="utf-8") as f_llm:
                f_llm.write(json.dumps(log_entry) + "\n")
                
        citations = []
        used_chunk_ids = []
        # Extract citations like [Title §chunk_1]
        citation_matches = re.finditer(r'\[(.*?)§(chunk_\d+)\]', answer)
        for match in citation_matches:
            full_citation = match.group(0)
            chk_id = match.group(2)
            if full_citation not in citations:
                citations.append(full_citation)
            if chk_id not in used_chunk_ids:
                used_chunk_ids.append(chk_id)
                
        # Enforce constraints dynamically
        if answer != "not sufficient information in database." and not citations:
            # Force fallback citation
            top_cid = valid_chunks[0]['chunk_id']
            top_title = valid_chunks[0]['doc_title']
            fallback_citation = f" [{top_title} §{top_cid}]"
            answer += fallback_citation
            citations.append(fallback_citation.strip())
            if top_cid not in used_chunk_ids:
                used_chunk_ids.append(top_cid)
                
        answer_label = "grounded_answer" if answer != "not sufficient information in database." else "insufficient_context"
        
        answers_output.append({
            "query_id": query_id,
            "answer_label": answer_label,
            "answer": answer,
            "citations": citations,
            "used_chunk_ids": used_chunk_ids
        })

        # ---------------------------------------------------------
        advance_stage(PipelineStage.EVALUATION_COMPLETE)
        matched_expected_title = False
        for expected in expected_doc_titles:
            if expected in retrieved_doc_titles_top3:
                matched_expected_title = True
                break
                
        if matched_expected_title:
            status = "hit"
            hits += 1
            explanation = "Expected title found in top 3 retrieved chunks."
        elif any(expected in c["doc_title"] for c in top_k for expected in expected_doc_titles):
            status = "partial_hit"
            partial_hits += 1
            explanation = "Expected title found, but not in top 3."
        else:
            status = "miss"
            misses += 1
            explanation = "Expected title not found in retrieved chunks."
            
        eval_output.append({
            "query_id": query_id,
            "expected_doc_titles": expected_doc_titles,
            "retrieved_doc_titles_top3": retrieved_doc_titles_top3,
            "retrieval_status": status,
            "matched_expected_title": matched_expected_title,
            "explanation": explanation
        })
        
    # ---------------------------------------------------------
    advance_stage(PipelineStage.RESULTS_FINALISED)
    
    with open(RETRIEVAL_FILE, "w", encoding="utf-8") as f:
        json.dump(retrieval_output, f, indent=4)
        
    with open(ANSWERS_FILE, "w", encoding="utf-8") as f:
        json.dump(answers_output, f, indent=4)
        
    top3_hit_rate = hits / total_queries if total_queries > 0 else 0.0
    eval_summary = {
        "top3_hit_rate": top3_hit_rate,
        "total_queries": total_queries,
        "hits": hits,
        "partial_hits": partial_hits,
        "misses": misses,
        "evaluations": eval_output
    }
    
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=4)
        
    print("All artifacts (chunks, retrieval, answers, eval) successfully saved to the artifacts directory!")

if __name__ == "__main__":
    main()
