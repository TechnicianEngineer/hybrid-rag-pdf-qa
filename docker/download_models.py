"""Runs while the Docker image is built (Linux). Downloads both models and checks them.

The build fails if the dense vector size is wrong or the BM25 encoder returns nothing,
so a broken model never reaches the running application.
"""
from __future__ import annotations

import os
import sys

from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

dense_name = os.environ["EMBEDDING_MODEL"]
expected_dim = int(os.environ["EMBEDDING_DIM"])
bm25_name = os.environ["BM25_MODEL"]

print(f"Downloading dense model {dense_name} ...", flush=True)
dense = SentenceTransformer(dense_name, device="cpu")
dim = len(dense.encode(["build check"], normalize_embeddings=True)[0])
if dim != expected_dim:
    sys.exit(f"ERROR: {dense_name} gives {dim} dimensions, expected {expected_dim}")
print(f"OK dense model, {dim} dimensions", flush=True)

print(f"Downloading BM25 model {bm25_name} ...", flush=True)
sparse = SparseTextEmbedding(model_name=bm25_name)
keywords = list(sparse.query_embed("invoice code AB-12"))[0].indices
if len(keywords) == 0:
    sys.exit("ERROR: BM25 encoder returned no keywords")
print(f"OK BM25 model, {len(keywords)} keywords", flush=True)
