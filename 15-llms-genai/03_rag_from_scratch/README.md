# 03 - RAG from Scratch

minimal Retrieval-Augmented Generation pipeline using FAISS + sentence-transformers. no LangChain.

## what's in here

- **SimpleRAG** — embed documents, index with FAISS, retrieve relevant chunks
- **dense retrieval** — semantic search using sentence-transformers embeddings
- **prompt formatting** — construct RAG prompts for LLM consumption

## how it works

1. embed all documents using sentence-transformers
2. build FAISS index for fast similarity search
3. on query, find top-k most similar documents
4. construct prompt with retrieved context for LLM

## usage

```bash
pip install faiss-cpu sentence-transformers
python rag.py
```

## connection to my projects

this connects directly to my [rag-knowledge-assistant](https://github.com/adityashirsatrao007/rag-knowledge-assistant) project. that one adds:
- BM25 hybrid search
- chunking strategies
- FastAPI backend
- Chroma as vector store

## TODOs

- [ ] add reranking with cross-encoder
- [ ] hybrid search (dense + BM25 sparse)
- [ ] evaluate retrieval metrics (MRR, recall@k)
- [ ] add chunk overlap for long documents
- [ ] test with different embedding models (e5, bge, gte)
