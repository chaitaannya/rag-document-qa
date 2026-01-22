import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.vectorstore import FaissVectorStore

load_dotenv()


class RAGSearch:
    def __init__(
        self,
        vectorstore: FaissVectorStore,
        llm_model: str = "llama-3.1-8b-instant",
    ):
        """
        RAGSearch expects an already-built/loaded vectorstore.
        This avoids rebuilding/loading multiple times.
        """
        self.vectorstore = vectorstore

        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please add it to your .env file like:\n"
                "GROQ_API_KEY=your_key_here"
            )

        self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)

        texts = []
        for r in results:
            if r.get("metadata") and isinstance(r["metadata"], dict):
                texts.append(r["metadata"].get("text", ""))

        context = "\n\n".join([t for t in texts if t.strip()])

        if not context:
            return "No relevant documents found."

        prompt = f"""
You are a helpful assistant.
Summarize the given context for the query.

Query: {query}

Context:
{context}

Summary:
""".strip()

        response = self.llm.invoke(prompt)
        return response.content
