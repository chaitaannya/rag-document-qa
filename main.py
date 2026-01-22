import os

from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch


if __name__ == "__main__":

    # 1) Load documents
    docs = load_all_documents("data")

    # 2) Create vector store
    store = FaissVectorStore("faiss_store")

    faiss_index_path = os.path.join("faiss_store", "faiss.index")

    # 3) Build index if not exists, else load it
    if os.path.exists(faiss_index_path):
        print("[INFO] FAISS index found. Loading existing vector store...")
        store.load()
    else:
        print("[INFO] FAISS index not found. Building vector store from documents...")
        store.build_from_documents(docs)

    # 4) Run RAG search + summarize
    rag_search = RAGSearch(vectorstore=store)

    query = "What is Machine Learning?"
    summary = rag_search.search_and_summarize(query, top_k=3)

    print("\nSummary:\n", summary)
