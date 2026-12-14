import logging
from graph.state import RouterState, FeatureVector
from features.extractors.behavioral_extractor import extract_behavioral_features
from features.extractors.contextual_extractor import extract_contextual_features
from features.extractors.historical_extractor import extract_historical_features

logger = logging.getLogger(__name__)

async def extract_features(state: RouterState) -> dict:
    msg = state["message"]
    logger.debug(f"[extract_features] msg={msg.message_id}")

    b_dict, profile = extract_behavioral_features(msg, state["indexes"], state["datasets"])
    c_dict = extract_contextual_features(msg, state["datasets"])
    h_dict = extract_historical_features(msg, state["indexes"], state["datasets"])

    fv = FeatureVector(
        **b_dict,
        **c_dict,
        **h_dict,
        personalization=profile
    )

    trace = state.get("node_trace", []) + ["extract_features"]
    return {"features": fv, "node_trace": trace}
