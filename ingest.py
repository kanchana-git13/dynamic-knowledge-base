from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


# -----------------------------
# Configuration
# -----------------------------

DOCUMENTS_PATH = Path("data/documents")
VECTOR_DB_PATH = "vector_store"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Load documents
# -----------------------------

def load_documents():
    documents = []

    for file_path in DOCUMENTS_PATH.iterdir():

        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )
            documents.extend(loader.load())

        elif file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

    return documents


# -----------------------------
# Create/update vector database
# -----------------------------

def update_vector_database():

    print("Checking knowledge base...")

    documents = load_documents()

    if not documents:
        print("No documents found.")
        return

    print(f"Loaded {len(documents)} documents.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"local_files_only": True}
)

    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name="dynamic_knowledge"
    )

    vector_db.add_documents(chunks)

    print("Knowledge base updated successfully.")


if __name__ == "__main__":
    update_vector_database()
