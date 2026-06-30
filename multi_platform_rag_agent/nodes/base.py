from schema import GraphState

def start_analysis(state: GraphState):
    """No-op node to trigger parallel analysis."""
    return state

def join_analysis(state: GraphState):
    """Join node for parallel analysis steps."""
    return state
