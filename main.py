# app/main.py
import os
import logging
import tempfile
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import Optional

from .core import (
    load_csv_bytes,
    normalize_whitespace_and_lower,
    remove_html_values_df,
    convert_data_types,
    recursive_keyvalue_chunk_auto,
    document_based_chunking,
    semantic_clustering_chunking,
    fixed_row_batching,
    embed_texts,
)
from .storage import GLOBAL_STORE
from .schemas import ProcessResponse, ChunkRequest, EmbedResponse, SearchRequest

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Chunking Optimizer API")

# A simple metadata holder for last processed file
APP_META = {
    "last_df": None,
    "last_chunks": [],
    "last_metas": [],
    "last_embeddings": None,
    "last_model": None,
    "last_store_info": None,
}

@app.get("/")
def root():
    return {"message": "Chunking Optimizer API - use /docs for interactive docs"}

@app.post("/process", response_model=ProcessResponse)
async def process_csv(
    file: UploadFile = File(...),
    chunk_method: Optional[str] = Form("semantic_cluster"),
    chunk_params: Optional[str] = Form(None)  # JSON string for params (optional)
):
    """
    Upload CSV, preprocess, chunk (using default or requested method), embed, and store (memory).
    Returns basic info and sample chunks.
    """
    data = await file.read()
    df, meta = load_csv_bytes(data)
    # basic preprocess pipeline
    df = remove_html_values_df(df)
    df = normalize_whitespace_and_lower(df)
    APP_META["last_df"] = df
    # choose chunking method
    try:
        if chunk_method == "semantic_cluster":
            chunks, metas = semantic_clustering_chunking(df)
        elif chunk_method == "recursive_kv":
            chunks = recursive_keyvalue_chunk_auto(df)
            metas = [{} for _ in chunks]
        elif chunk_method == "fixed_row":
            # default 50 rows per batch
            chunks, metas = fixed_row_batching(df, rows_per_batch=50)
        elif chunk_method == "document_based":
            # require a key column fallback to first column
            key_col = df.columns[0]
            chunks, metas = document_based_chunking(df, key_col)
        else:
            raise HTTPException(status_code=400, detail="unknown chunk_method")
    except Exception as e:
        logger.exception("Chunking failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    APP_META["last_chunks"] = chunks
    APP_META["last_metas"] = metas

    # embeddings
    model, emb_arr = embed_texts(chunks)
    APP_META["last_model"] = model
    APP_META["last_embeddings"] = emb_arr

    # store in memory
    store_info = GLOBAL_STORE.add(chunks, emb_arr, metas)
    APP_META["last_store_info"] = store_info

    sample_chunks = chunks[:5]
    return ProcessResponse(
        status="success",
        rows=int(meta["rows"]),
        cols=int(meta["cols"]),
        chunks_count=len(chunks),
        sample_chunks=sample_chunks
    )

@app.post("/chunk")
async def chunk_only(req: ChunkRequest):
    """
    Re-chunk the last uploaded dataframe with chosen method (no re-upload).
    """
    df = APP_META.get("last_df")
    if df is None:
        raise HTTPException(status_code=400, detail="No dataframe loaded. Upload via /process first.")
    method = req.method
    params = req.params or {}
    conversion_map = req.conversion_map or {}
    if conversion_map:
        df = convert_data_types(df, conversion_map)
        APP_META["last_df"] = df
    if method == "semantic_cluster":
        chunks, metas = semantic_clustering_chunking(df,
                                                     n_clusters=params.get("n_clusters"),
                                                     chunk_size=params.get("chunk_size", 400),
                                                     overlap=params.get("overlap", 50))
    elif method == "recursive_kv":
        chunks = recursive_keyvalue_chunk_auto(df)
        metas = [{} for _ in chunks]
    elif method == "fixed_row":
        chunks, metas = fixed_row_batching(df, rows_per_batch=params.get("rows_per_batch", 50))
    elif method == "document_based":
        key_col = params.get("key_column", df.columns[0])
        chunks, metas = document_based_chunking(df, key_col, token_limit=params.get("token_limit", 2000), preserve_headers=params.get("preserve_headers", True))
    else:
        raise HTTPException(status_code=400, detail="unsupported chunk method")
    APP_META["last_chunks"] = chunks
    APP_META["last_metas"] = metas
    return {"status":"ok","chunks": len(chunks)}

@app.post("/embed", response_model=EmbedResponse)
async def embed_now(model_name: Optional[str] = Form("all-MiniLM-L6-v2")):
    """
    Embed last chunks and store embeddings to memory store.
    """
    chunks = APP_META.get("last_chunks")
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks available. Run /process or /chunk first.")
    model, emb_arr = embed_texts(chunks, model_name)
    APP_META["last_model"] = model
    APP_META["last_embeddings"] = emb_arr
    store_info = GLOBAL_STORE.add(chunks, emb_arr, APP_META.get("last_metas"))
    APP_META["last_store_info"] = store_info
    return EmbedResponse(status="ok", n_vectors=int(store_info["n_vectors"]))

@app.post("/search")
async def search(req: SearchRequest):
    """
    Search the memory store for the query (embedding generated using last model if available).
    """
    q = req.query
    k = req.top_k
    if APP_META.get("last_model") is not None:
        try:
            q_emb = APP_META["last_model"].encode([q])
            q_arr = np.asarray(q_emb, dtype=np.float32)
        except Exception as e:
            logger.warning("Embedding query failed with model: %s", e)
            rng = np.random.RandomState(abs(hash(q)) % (2**32))
            dim = APP_META["last_embeddings"].shape[1] if APP_META["last_embeddings"] is not None and APP_META["last_embeddings"].ndim==2 else 256
            q_arr = rng.rand(1, dim).astype(np.float32)
    else:
        rng = np.random.RandomState(abs(hash(q)) % (2**32))
        dim = APP_META["last_embeddings"].shape[1] if APP_META["last_embeddings"] is not None and APP_META["last_embeddings"].ndim==2 else 256
        q_arr = rng.rand(1, dim).astype(np.float32)

    docs, dists, metas = GLOBAL_STORE.query(q_arr, k=k)
    results = []
    for i, doc in enumerate(docs):
        results.append({
            "text": doc,
            "distance": float(dists[i]) if i < len(dists) else None,
            "meta": metas[i] if i < len(metas) else None
        })
    return {"query": q, "results": results}

@app.get("/status")
async def status():
    return {
        "has_df": APP_META["last_df"] is not None,
        "n_chunks": len(APP_META["last_chunks"]),
        "n_vectors": APP_META["last_store_info"]["n_vectors"] if APP_META["last_store_info"] else 0
    }
