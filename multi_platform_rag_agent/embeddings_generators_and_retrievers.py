import os
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from doc_loader import load_dir_md_docs

# Default models
# HUGGINGFACE_MODEL = "google/embeddinggemma-300m"
HUGGINGFACE_MODEL = "ibm-granite/granite-embedding-278m-multilingual"
OPENROUTER_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
GOOGLE_MODEL = "gemini-embedding-2-preview"


def get_embeddings(provider: str = "huggingface"):
    """Factory function to get embeddings provider."""
    provider = provider.lower()
    if provider == "huggingface":
        return HuggingFaceEndpointEmbeddings(model=HUGGINGFACE_MODEL)
    elif provider == "openrouter":
        return OpenAIEmbeddings(
            model=OPENROUTER_MODEL,
            openai_api_key=os.getenv("OPENROUTER_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1",
        )
    elif provider == "google":
        # batch_size is capped at 5 because the Google Generative AI API (especially
        # the free tier / preview models) enforces a strict per-request document limit.
        # Sending more documents than the API accepts causes it to silently return fewer
        # embeddings than expected, triggering the FAISS length-mismatch error.
        return GoogleGenerativeAIEmbeddings(
            model=GOOGLE_MODEL,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            output_dimensionality=768,
            batch_size=1,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")


# Use huggingface as default for the global instance (backward compatibility)
embeddings = get_embeddings("huggingface")


def get_index_path(company: str):
    return os.path.join("index", company.lower())


def load_retriever(company: str, provider: str = "huggingface"):
    index_path = get_index_path(company)

    # Use specific provider if provided
    current_embeddings = get_embeddings(provider)

    if os.path.exists(index_path):
        try:
            vector_store = FAISS.load_local(
                index_path, current_embeddings, allow_dangerous_deserialization=True
            )
            return vector_store.as_retriever(search_kwargs={"k": 5})
        except Exception as e:
            print(f"Error loading index for {company}: {e}")
            return None
    else:
        print(
            f"Index for {company} not found at {index_path}. Retrieval will fallback to grep."
        )
        return None


def generate_embeddings(
    company: str, provider: str = "huggingface", force: bool = False
):
    company = company.lower()
    index_path = get_index_path(company)

    if os.path.exists(index_path) and not force:
        raise FileExistsError(
            f"Embeddings for '{company}' already exist at {index_path}. "
            "Use --force to regenerate."
        )

    current_embeddings = get_embeddings(provider)

    print(f"Generating embeddings for {company} using {provider}...")
    data_path = os.path.join("..", "data", company)

    if not os.path.exists(data_path):
        print(f"Error: Data path {data_path} does not exist.")
        return False

    docs = load_dir_md_docs(data_path)
    if not docs:
        print(f"No documents found for {company} in {data_path}")
        return False

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)
    chunks = text_splitter.split_documents(docs)

    # Manual batching to avoid length mismatch errors with some providers (e.g. Google)
    batch_size = 50
    vector_store = None

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        print(f"  Indexing batch {i // batch_size + 1} ({len(batch)} documents)...")
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, current_embeddings)
        else:
            vector_store.add_documents(batch)

    os.makedirs("index", exist_ok=True)
    vector_store.save_local(index_path)
    print(f"Successfully generated and saved index for {company} to {index_path}")
    return True


# Lazy loading retrievers
_retrievers = {}


def get_company_retriever(company: str, provider: str = "huggingface"):
    if not company:
        return None

    company = company.lower()
    cache_key = f"{company}_{provider}"
    if cache_key not in _retrievers:
        _retrievers[cache_key] = load_retriever(company, provider)
    return _retrievers[cache_key]
