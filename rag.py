from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate


# -----------------------------
# Configuration
# -----------------------------

VECTOR_DB_PATH = "vector_store"
COLLECTION_NAME = "dynamic_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:3b"


# -----------------------------
# Load embedding model
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"local_files_only": True}
)


# -----------------------------
# Load vector database
# -----------------------------

vector_db = Chroma(
    persist_directory=VECTOR_DB_PATH,
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME
)


# -----------------------------
# Create retriever
# -----------------------------

def get_retriever():

    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    return vector_db.as_retriever(
        search_kwargs={"k": 3}
    )


# -----------------------------
# Load Llama
# -----------------------------

llm = OllamaLLM(
    model=OLLAMA_MODEL
)


# -----------------------------
# Prompt
# -----------------------------

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful knowledge-base assistant.

Answer the user's question using the information provided
in the knowledge base.

If the answer cannot be found in the knowledge base,
clearly say that the information is not available in the
current knowledge base.

Do not invent facts.

Knowledge Base:
{context}

User Question:
{question}

Answer:
"""
)


# -----------------------------
# Generate answer
# -----------------------------

def get_answer(question):

   retriever = get_retriever()

documents = retriever.invoke(question) 
    if not documents:
        return "I could not find relevant information in the knowledge base."

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    answer = llm.invoke(formatted_prompt)

    return answer