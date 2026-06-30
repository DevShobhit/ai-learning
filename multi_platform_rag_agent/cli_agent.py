import os
import sys

from main import workflow


def chatbot():
    print("--- Support Triage Chatbot ---")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        issue = input("User Issue: ")
        if issue.lower() in ["exit", "quit"]:
            break

        subject = input("Subject (Optional): ")
        company = input("Company (Optional): ")

        initial_state = {
            "issue": issue,
            "subject": subject or "",
            "company": company or None,
            "related_docs": [],
            "search_queries": [],
            "grep_terms": [],
            "related_companies": [],
        }

        print("\nProcessing...\n")
        try:
            final_state = workflow.invoke(initial_state)

            print(f"Relevant Docs: {final_state['related_docs']}")

            print(f"STATUS: {final_state['response_status'].upper()}")
            print(f"REQUEST TYPE: {final_state['request_type']}")
            print(f"PRODUCT AREA: {final_state['product_area']}")
            print(
                f"URGENCY: {final_state['urgency_score']} | RISK: {final_state['risk_score']}"
            )
            print("-" * 30)
            print(f"RESPONSE:\n{final_state['response']}")
            print("-" * 30)
            print(f"JUSTIFICATION: {final_state['response_justification']}\n")
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    chatbot()
