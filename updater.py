from pathlib import Path
import json
import hashlib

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
COLLECTION_NAME = "dynamic_knowledge"

TRACKING_FILE = Path("processed_documents.json")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Create file hash
# -----------------------------

def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()


# -----------------------------
# Load tracking information
# -----------------------------

def load_processed_files():

    if not TRACKING_FILE.exists():
        return {}

    with open(TRACKING_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# -----------------------------
# Save tracking information
# -----------------------------

def save_processed_files(processed_files):

    with open(
        TRACKING_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            processed_files,
            file,
            indent=4
        )


# -----------------------------
# Load a document
# -----------------------------

def load_document(file_path):

    if file_path.suffix.lower() == ".txt":

        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

        return loader.load()

    elif file_path.suffix.lower() == ".pdf":

        loader = PyPDFLoader(str(file_path))

        return loader.load()

    return []


# -----------------------------
# Update knowledge base
# -----------------------------

def update_knowledge_base():

    print("\nChecking for new information...")

    processed_files = load_processed_files()

    new_documents = []

    files_to_process = []

    # Check all documents
    for file_path in DOCUMENTS_PATH.iterdir():

        if file_path.suffix.lower() not in [".txt", ".pdf"]:
            continue

        file_hash = get_file_hash(file_path)

        previous_hash = processed_files.get(
            file_path.name
        )

        # New or modified document
        if previous_hash != file_hash:

            print(
                f"New or modified document detected: "
                f"{file_path.name}"
            )

            documents = load_document(file_path)

            new_documents.extend(documents)

            files_to_process.append(
                (file_path.name, file_hash)
            )

    # Nothing new
    if not new_documents:

        print("No new information found.")

        return

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(
        new_documents
    )

    print(
        f"Created {len(chunks)} new chunks."
    )

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "local_files_only": True
        }
    )

    # Existing Chroma database
    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # Add new information
    vector_db.add_documents(chunks)

    # Update tracking information
    for filename, file_hash in files_to_process:

        processed_files[filename] = file_hash

    save_processed_files(processed_files)

    print(
        f"Added {len(chunks)} chunks to the knowledge base."
    )

    print("Knowledge base updated successfully.")


# -----------------------------
# Run updater
# -----------------------------

if __name__ == "__main__":

    update_knowledge_base()