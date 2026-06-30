from langchain_core.messages import HumanMessage

from llm_model import model
from prompts import JUSTIFICATION_PROMPT, RESPONSE_PROMPT
from schema import GraphState


def escalate(state: GraphState):
    """Dedicated escalation node."""
    msg = "I'm sorry, but I cannot resolve this request directly due to its sensitive nature or lack of specific documentation. I have escalated this ticket to a human specialist."
    if state["request_type"] == "invalid":
        msg = "I'm sorry, but this request appears to be out of scope or invalid for our support services. I have escalated this for a final review by a human specialist."
    elif state["risk_score"] >= 3:
        msg = "Due to the high-risk nature of this issue, I am immediately escalating this to our security and fraud specialist team."

    return {"response": msg, "response_status": "escalated"}


def generate_response(state: GraphState):
    try:
        # Check if we already have an escalation message from a previous node
        if state.get("response_status") == "escalated" and state.get("response"):
            return state

        docs_text = "\n\n".join(state.get("related_docs", []))
        prompt = RESPONSE_PROMPT.format(
            company=state.get("company") or "Unknown",
            subject=state["subject"],
            issue=state["issue"],
            docs=docs_text if docs_text else "No relevant documentation found.",
        )

        msg = model.invoke([HumanMessage(content=prompt)])
        content = msg.content
        if isinstance(content, list):
            res = "".join(
                [c if isinstance(c, str) else c.get("text", "") for c in content]
            ).strip()
        else:
            res = content.strip()

        # Final check if model suggested escalation
        status = "replied"
        if "escalated" in res.lower() or "human specialist" in res.lower():
            status = "escalated"

        return {"response": res, "response_status": status}
    except Exception as e:
        print(f"Error in generate_response: {e}")
        error_msg = (
            "I apologize, but I encountered an internal error while processing your request. "
            "To ensure you receive the most accurate assistance, I have escalated this ticket to our support team for immediate review."
        )
        return {
            "response": error_msg,
            "response_status": "escalated",
            "response_justification": f"System error during response generation: {str(e)}",
        }


def generate_justification(state: GraphState):
    try:
        docs_text = "\n\n".join(state.get("related_docs", []))
        prompt = JUSTIFICATION_PROMPT.format(
            subject=state["subject"],
            issue=state["issue"],
            docs=docs_text if docs_text else "No relevant documentation found.",
            request_type=state["request_type"],
            product_area=state["product_area"],
            status=state["response_status"],
        )

        msg = model.invoke([HumanMessage(content=prompt)])
        content = msg.content
        if isinstance(content, list):
            res = "".join(
                [c if isinstance(c, str) else c.get("text", "") for c in content]
            ).strip()
        else:
            res = content.strip()

        return {"response_justification": res}
    except Exception as e:
        print(f"Error in generate_justification: {e}")
        return {
            "response_justification": "Triage completed with fallback logic due to system error."
        }
