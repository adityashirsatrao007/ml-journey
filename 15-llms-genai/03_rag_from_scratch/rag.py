"""
Minimal RAG Pipeline from Scratch
FAISS + sentence-transformers, NO LangChain
this connects to my rag-knowledge-assistant project

TODO: add reranking step
TODO: add hybrid search (dense + sparse)
TODO: evaluate with different embedding models
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class SimpleRAG:
    """
    minimal RAG: embed docs -> index with FAISS -> retrieve relevant chunks
    no LangChain, no LlamaIndex, just raw libraries
    """

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print(f"loading embedding model: {model_name}")
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.doc_embeddings = None

    def add_documents(self, docs):
        """embed and index documents"""
        self.documents.extend(docs)
        new_embeddings = self.embedder.encode(docs, show_progress_bar=True)

        if self.doc_embeddings is None:
            self.doc_embeddings = new_embeddings
        else:
            self.doc_embeddings = np.vstack([self.doc_embeddings, new_embeddings])

        # build/rebuild FAISS index
        dim = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.doc_embeddings.astype("float32"))

        print(f"indexed {len(self.documents)} documents, embedding dim: {dim}")
        # print(f"index shape: {self.index.ntotal}")  # debug

    def retrieve(self, query, top_k=3):
        """find most similar documents to query"""
        query_emb = self.embedder.encode([query])

        distances, indices = self.index.search(query_emb.astype("float32"), top_k)

        results = []
        for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.documents):
                results.append({
                    "rank": i + 1,
                    "document": self.documents[idx],
                    "distance": float(dist),
                    # print(f"  result {i+1}: dist={dist:.4f}")  # debug
                })
        return results

    def query(self, question, top_k=3):
        """full RAG query — retrieve and format context"""
        results = self.retrieve(question, top_k=top_k)

        print(f"\nquery: {question}")
        print(f"retrieved {len(results)} documents:\n")

        context_parts = []
        for r in results:
            print(f"  [{r['rank']}] (dist: {r['distance']:.4f})")
            print(f"      {r['document'][:100]}...")
            context_parts.append(r["document"])

        context = "\n\n".join(context_parts)

        # TODO: pass context to an LLM for answer generation
        # this is where you'd call openai/anthropic/local model
        prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:"""

        print(f"\n--- prompt (send to LLM) ---")
        print(prompt[:500] + "..." if len(prompt) > 500 else prompt)

        return {
            "question": question,
            "context": context,
            "sources": results,
            "prompt": prompt,
        }


if __name__ == "__main__":
    # sample documents — in real use, these would be from your knowledge base
    docs = [
        "The transformer architecture uses self-attention mechanisms instead of recurrent layers.",
        "BERT is a bidirectional transformer pre-trained on masked language modeling.",
        "GPT uses causal (autoregressive) language modeling with a decoder-only architecture.",
        "Fine-tuning updates all model parameters on a downstream task.",
        "LoRA reduces the number of trainable parameters by using low-rank decomposition.",
        "RAG combines retrieval from external documents with language model generation.",
        "Sentence-transformers provide dense embeddings for semantic search tasks.",
        "FAISS is a library for efficient similarity search and clustering of dense vectors.",
        "The attention mechanism computes weighted sums of values based on query-key similarity.",
        "Transfer learning allows pre-trained models to be adapted to new tasks with less data.",
    ]

    rag = SimpleRAG()
    rag.add_documents(docs)

    # test queries
    rag.query("What is the difference between BERT and GPT?")
    print("\n" + "=" * 60)
    rag.query("How does LoRA reduce parameters?")
    print("\n" + "=" * 60)
    rag.query("What is RAG and how does it work?")
