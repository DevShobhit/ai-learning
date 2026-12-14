import csv
import logging
from pathlib import Path
from graph.state import RouterState, DecisionRow
from config.settings import settings

logger = logging.getLogger(__name__)

# Module-level accumulator - shared across all graph invocations in a single run
_output_rows: list[DecisionRow] = []

def reset_output():
    """Call before each pipeline run to clear accumulated rows."""
    global _output_rows
    _output_rows = []

def get_accumulated_rows() -> list[DecisionRow]:
    """Return all accumulated rows for final CSV write."""
    return list(_output_rows)

async def write_output_csv(state: RouterState) -> dict:
    """
    Node: write_output_csv
    Accumulates the decision row for this message. The actual CSV flush happens
    in main.py after all messages are processed, so we don't rewrite the file
    on every single message invocation.
    """
    msg = state["message"]
    act = state.get("action", "digest")
    m_type = state.get("message_type", "unknown")
    reason = state.get("reason", "Routing decision completed.")
    conf = state.get("confidence", 0.75)
    ev_list = state.get("evidence", [])

    ev_str = ";".join(e.message_id for e in ev_list) if ev_list else "none"

    row = DecisionRow(
        message_id=msg.message_id,
        action=act,
        message_type=m_type,
        reason=reason,
        confidence=round(conf, 4),
        evidence_message_ids=ev_str
    )

    _output_rows.append(row)
    logger.debug(f"[write_output_csv] Accumulated msg={msg.message_id} action={act} type={m_type} conf={conf:.3f}")

    trace = state.get("node_trace", []) + ["write_output_csv"]
    return {"node_trace": trace}


def flush_output_csv(output_path: str) -> int:
    """
    Write all accumulated rows to the output CSV.
    Returns the number of rows written.
    Called once by main.py after the graph finishes all messages.
    """
    rows = get_accumulated_rows()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"
        ])
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())

    logger.info(f"[write_output_csv] Flushed {len(rows)} rows to {output_path}")
    return len(rows)
