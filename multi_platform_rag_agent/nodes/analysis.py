from langchain_core.messages import HumanMessage

from llm_model import model
from prompts import (
    INFER_COMPANY_PROMPT,
    PRODUCT_AREA_PROMPT,
    REQUEST_TYPE_PROMPT,
    SUBJECT_RELEVANCE_PROMPT,
    URGENCY_RISK_PROMPT,
)
from schema import (
    CompanyExtractionOutput,
    GraphState,
    ProductAreaOutput,
    RequestTypeOutput,
    SubjectRelevanceOutput,
    UrgencyRiskOutput,
)


def get_request_type(state: GraphState):
    try:
        structured_model = model.with_structured_output(RequestTypeOutput)
        prompt = REQUEST_TYPE_PROMPT.format(
            subject=state["subject"], issue=state["issue"]
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])
        if res is None:
            raise ValueError("Model returned None")
        return {"request_type": res.request_type}
    except Exception as e:
        print(f"Error in get_request_type: {e}")
        # Default to bug on error as it's more likely to need human eyes if classification fails
        return {"request_type": "bug"}


def get_subject_relevance(state: GraphState):
    try:
        structured_model = model.with_structured_output(SubjectRelevanceOutput)
        prompt = SUBJECT_RELEVANCE_PROMPT.format(
            subject=state["subject"], issue=state["issue"]
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])
        if res is None:
            raise ValueError("Model returned None")
        return {"subject_relevance": res.relevance}
    except Exception as e:
        print(f"Error in get_subject_relevance: {e}")
        return {"subject_relevance": "relevant"}


def filter_subject_noise(state: GraphState):
    noise = ["URGENT", "HELP", "!!!", "???"]
    cleaned = state["subject"]
    for n in noise:
        cleaned = cleaned.replace(n, "")
    return {"subject": cleaned.strip()}


def get_product_area(state: GraphState):
    try:
        structured_model = model.with_structured_output(ProductAreaOutput)
        prompt = PRODUCT_AREA_PROMPT.format(
            company=state.get("company") or "Unknown",
            subject=state["subject"],
            issue=state["issue"],
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])
        if res is None:
            raise ValueError("Model returned None")
        return {"product_area": res.product_area}
    except Exception as e:
        print(f"Error in get_product_area: {e}")
        return {"product_area": "General Inquiry"}


def assess_urgency_risk(state: GraphState):
    try:
        structured_model = model.with_structured_output(UrgencyRiskOutput)
        prompt = URGENCY_RISK_PROMPT.format(
            subject=state["subject"], issue=state["issue"]
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])
        if res is None:
            raise ValueError("Model returned None")
        return {"urgency_score": res.urgency, "risk_score": res.risk}
    except Exception as e:
        print(f"Error in assess_urgency_risk: {e}")
        # Default to medium urgency and risk on error
        return {"urgency_score": 2, "risk_score": 2}


def get_company_info(state: GraphState):
    try:
        structured_model = model.with_structured_output(CompanyExtractionOutput)
        prompt = INFER_COMPANY_PROMPT.format(
            input=f"Subject: {state['subject']}\nIssue: {state['issue']}"
        )
        res = structured_model.invoke([HumanMessage(content=prompt)])

        if res is None:
            raise ValueError("Model returned None")

        companies = res.company_names
        if state.get("company") and state["company"] not in companies:
            companies.append(state["company"])

        known = ["HackerRank", "Claude", "Visa"]
        filtered = [c for c in companies if any(k.lower() in c.lower() for k in known)]

        return {
            "related_companies": filtered
            if filtered
            else ["HackerRank", "Claude", "Visa"],
            "company_type": res.context_type,
        }
    except Exception as e:
        print(f"Error in get_company_info: {e}")
        text = (state["subject"] + " " + state["issue"]).lower()
        found = []
        for c in ["HackerRank", "Claude", "Visa"]:
            if c.lower() in text:
                found.append(c)
        if state.get("company") and state["company"] not in found:
            found.append(state["company"])
        return {
            "related_companies": found if found else ["HackerRank", "Claude", "Visa"],
            "company_type": "generic",
        }
