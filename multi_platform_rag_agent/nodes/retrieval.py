import os
import re

from langchain_core.messages import HumanMessage

from embeddings_generators_and_retrievers import get_company_retriever
from llm_model import model
from prompts import GREP_TERMS_PROMPT, SEARCH_QUERY_PROMPT, SEARCH_RELEVANCE_PROMPT
from schema import GraphState, RelevanceCheckOutput, SearchQueryOutput
from search_utils import grep_search


def start_retrieval(state: GraphState):
    """No-op node to start retrieval phase."""
    return {"related_docs": []}


def vector_retrieval(state: GraphState):
    """Fetch documents from vector database using default provider from env."""
    all_docs = []
    provider = os.getenv("EMBEDDINGS_PROVIDER", "huggingface")
    try:
        for company in state["related_companies"]:
            retriever = get_company_retriever(company, provider=provider)
            if retriever:
                docs = retriever.invoke(state["issue"])
                all_docs.extend([f"[{company}] {d.page_content}" for d in docs])
    except Exception as e:
        print(f"Error in vector retrieval: {e}")
    return {"related_docs": all_docs}


def generate_queries(state: GraphState):
    """Generate semantic search queries for vector retrieval."""
    try:
        structured_model = model.with_structured_output(SearchQueryOutput)
        prompt = SEARCH_QUERY_PROMPT.format(
            subject=state["subject"], issue=state["issue"]
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])
        return {"search_queries": res.keywords}
    except Exception as e:
        print(f"Error in generate_queries: {e}")
        return {"search_queries": []}


def generate_grep_terms(state: GraphState):
    """Generate a rich set of short keyword terms specifically for grep/text search."""
    try:
        structured_model = model.with_structured_output(SearchQueryOutput)
        prompt = GREP_TERMS_PROMPT.format(
            subject=state["subject"], issue=state["issue"]
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])

        # Keep terms that are 1-3 words; drop pure stop-word entries
        _STOP = {"the", "a", "an", "is", "in", "on", "for", "of", "to", "and", "or"}
        terms = [
            k.strip()
            for k in res.keywords
            if 1 <= len(k.split()) <= 3
            and k.strip().lower() not in _STOP
        ]

        # Fallback: extract meaningful tokens from subject + issue text
        if not terms:
            text = f"{state['subject']} {state['issue']}"
            tokens = re.findall(r"\b[a-zA-Z][a-zA-Z0-9\-]{3,}\b", text)
            terms = list(dict.fromkeys(t.lower() for t in tokens))[:15]

        # Deduplicate while preserving order
        seen = set()
        unique_terms = []
        for t in terms:
            key = t.lower()
            if key not in seen:
                seen.add(key)
                unique_terms.append(t)

        return {"grep_terms": unique_terms[:15]}
    except Exception as e:
        print(f"Error in generate_grep_terms: {e}")
        return {"grep_terms": []}


def grep_retrieval(state: GraphState):
    """Fetch documents using keyword search in company-specific directories."""
    all_docs = []
    try:
        terms = state.get("grep_terms") or []
        if terms:
            companies = state.get("related_companies") or []
            # Use .invoke() for StructuredTool objects
            grep_results = grep_search.invoke(
                {"keywords": terms, "companies": companies}
            )
            all_docs.extend([f"[Grep] {snippet}" for snippet in grep_results])
    except Exception as e:
        print(f"Error in grep retrieval: {e}")
    return {"related_docs": all_docs}


def validate_docs(state: GraphState):
    unique_docs = list(set(state["related_docs"]))
    if not unique_docs:
        return {"related_docs": []}

    relevant_docs = []
    try:
        relevance_model = model.with_structured_output(RelevanceCheckOutput)
        for doc in unique_docs[:10]:
            check_prompt = SEARCH_RELEVANCE_PROMPT.format(
                issue=state["issue"], snippet=doc
            )
            check = relevance_model.invoke([HumanMessage(content=check_prompt)])
            if check.is_relevant:
                relevant_docs.append(doc)

        if not relevant_docs and unique_docs:
            relevant_docs = unique_docs[:3]
    except Exception as e:
        print(f"Error in validate_docs: {e}")
        relevant_docs = unique_docs[:5]

    return {"related_docs": relevant_docs}
