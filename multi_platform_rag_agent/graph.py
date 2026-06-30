from langgraph.graph import END, START, StateGraph
from schema import GraphState

from nodes.analysis import (
    get_request_type,
    get_subject_relevance,
    filter_subject_noise,
    get_product_area,
    assess_urgency_risk,
    get_company_info,
)
from nodes.retrieval import (
    start_retrieval,
    vector_retrieval,
    generate_queries,
    generate_grep_terms,
    grep_retrieval,
    validate_docs,
)
from nodes.response import (
    escalate,
    generate_response,
    generate_justification,
)
from nodes.base import start_analysis, join_analysis

# --- Decision Logic ---

def decide_subject_action(state: GraphState):
    if state["subject_relevance"] == "noisy":
        return "filter_subject_noise"
    return "start_analysis"

def decide_retrieval_path(state: GraphState):
    if state["request_type"] == "invalid" or state["risk_score"] >= 3:
        return "escalate"
    return "start_retrieval"

def decide_after_validation(state: GraphState):
    if not state["related_docs"]:
        return "escalate"
    return "generate_response"

# --- Graph Definition ---

def create_graph():
    graph = StateGraph(GraphState)

    # Add Nodes
    graph.add_node("get_subject_relevance", get_subject_relevance)
    graph.add_node("filter_subject_noise", filter_subject_noise)
    graph.add_node("start_analysis", start_analysis)
    graph.add_node("get_request_type", get_request_type)
    graph.add_node("get_company_info", get_company_info)
    graph.add_node("get_product_area", get_product_area)
    graph.add_node("assess_urgency_risk", assess_urgency_risk)
    graph.add_node("join_analysis", join_analysis)
    graph.add_node("start_retrieval", start_retrieval)
    graph.add_node("vector_retrieval", vector_retrieval)
    # graph.add_node("generate_queries", generate_queries)
    graph.add_node("generate_grep_terms", generate_grep_terms)
    graph.add_node("grep_retrieval", grep_retrieval)
    graph.add_node("validate_docs", validate_docs)
    graph.add_node("escalate", escalate)
    graph.add_node("generate_response", generate_response)
    graph.add_node("generate_justification", generate_justification)

    # Define Edges
    graph.add_edge(START, "get_subject_relevance")
    graph.add_conditional_edges(
        "get_subject_relevance",
        decide_subject_action,
        {
            "filter_subject_noise": "filter_subject_noise",
            "start_analysis": "start_analysis",
        },
    )
    graph.add_edge("filter_subject_noise", "start_analysis")

    # Parallel Fan-out Analysis
    graph.add_edge("start_analysis", "get_request_type")
    graph.add_edge("start_analysis", "get_company_info")
    graph.add_edge("start_analysis", "get_product_area")
    graph.add_edge("start_analysis", "assess_urgency_risk")

    # Fan-in Analysis
    graph.add_edge("get_request_type", "join_analysis")
    graph.add_edge("get_company_info", "join_analysis")
    graph.add_edge("get_product_area", "join_analysis")
    graph.add_edge("assess_urgency_risk", "join_analysis")

    # Conditional path after analysis
    graph.add_conditional_edges(
        "join_analysis",
        decide_retrieval_path,
        {
            "start_retrieval": "start_retrieval",
            "escalate": "escalate",
        },
    )

    # Parallel Fan-out Retrieval
    graph.add_edge("start_retrieval", "vector_retrieval")
    # graph.add_edge("start_retrieval", "generate_queries")
    graph.add_edge("start_retrieval", "generate_grep_terms")
    graph.add_edge("generate_grep_terms", "grep_retrieval")

    # Fan-in Retrieval
    graph.add_edge("vector_retrieval", "validate_docs")
    graph.add_edge("grep_retrieval", "validate_docs")

    graph.add_conditional_edges(
        "validate_docs",
        decide_after_validation,
        {
            "generate_response": "generate_response",
            "escalate": "escalate",
        },
    )

    graph.add_edge("generate_response", "generate_justification")
    graph.add_edge("escalate", "generate_justification")
    graph.add_edge("generate_justification", END)

    return graph.compile()

workflow = create_graph()
