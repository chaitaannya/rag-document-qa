# RAG Document QA (Basic Implementation)

This is a basic RAG (Retrieval Augmented Generation) implementation that I built while learning Generative AI.

The idea is simple: instead of the model answering randomly, it first retrieves relevant content from my local PDFs and text files, and then generates the final answer using that context.

What this project does

Loads documents from local storage (PDF + TXT)

Splits the text into chunks

Creates embeddings for the chunks

Stores them in a vector database (Chroma,Faiss)

Retrieves the most relevant chunks for a user query

Generates the final response using the retrieved context


## How to run
1) Install dependencies:
pip install -r requirements.txt

2) Run the project:
python main.py

## Example (how it works)

You ask something like:

"What is machine learning?"

It will:

search inside the stored documents

retrieve the most relevant parts

generate the answer based on that retrieved content

Notes

This is not a full app with frontend, it’s mainly focused on the core RAG pipeline

The documents used are just sample PDFs/TXT files stored locally

Vector store files are generated locally while running

here's the output from the rag pipeline executed on my pc:
![Demo](image.png)

## Tech Stack

- Python  
- LangChain  
- FAISS (vector similarity search + local vector store)  
- SentenceTransformers (`all-MiniLM-L6-v2`) for embeddings  
- PyPDF (`pypdf`) + TextLoader for document loading  
- python-dotenv for environment variable handling  
- Groq API + `langchain-groq` (LLM integration)  
