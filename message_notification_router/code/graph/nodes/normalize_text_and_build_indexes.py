import logging
from graph.state import RouterState
from dataio.normalizer import normalize_message
from dataio.indexer import build_indexes

logger = logging.getLogger(__name__)

async def normalize_text_and_build_indexes(state: RouterState) -> dict:
    """
    Node: normalize_text_and_build_indexes
    Called once per message in the pipeline. The message is already normalized
    before graph entry (in main.py), so this node is a passthrough that logs
    and ensures node_trace is initialized.
    Indexes are also pre-built and passed in via state.
    """
    msg = state["message"]
    logger.debug(f"[normalize_text_and_build_indexes] msg={msg.message_id} text_len={len(msg.normalized_text)}")

    trace = state.get("node_trace", []) + ["normalize_text_and_build_indexes"]
    return {"node_trace": trace}
