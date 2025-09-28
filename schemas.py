# app/schemas.py
from typing import List, Optional, Dict, Any
from pydantic import BaseModel

class ProcessResponse(BaseModel):
    status: str
    rows: int
    cols: int
    chunks_count: int
    sample_chunks: Optional[List[str]]

class ChunkRequest(BaseModel):
    method: str  # 'semantic_cluster','recursive_kv','fixed_row','document_based'
    params: Optional[Dict[str, Any]] = {}
    conversion_map: Optional[Dict[str, str]] = {}

class EmbedResponse(BaseModel):
    status: str
    n_vectors: int

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
