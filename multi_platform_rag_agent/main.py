import os

from dotenv import load_dotenv

from graph import workflow

load_dotenv()


def run_triage(issue: str, subject: str, company: str = None):
    """
    Run the triage workflow for a single issue.
    """
    initial_state = {
        "issue": issue,
        "subject": subject,
        "company": company,
        "related_docs": [],
        "search_queries": [],
        "grep_terms": [],
        "related_companies": [],
    }

    # Run the graph
    final_state = workflow.invoke(initial_state)
    return final_state


if __name__ == "__main__":
    # Generate graph visualization on run
    try:
        mermaid_src = workflow.get_graph().draw_mermaid()
        with open("graph.mmd", "w", encoding="utf-8") as f:
            f.write(mermaid_src)
        print("Graph visualization saved to graph.mmd")
    except Exception as e:
        print(f"Could not generate graph visualization: {e}")

    # Example usage if run directly

    test_issue = "I completed a HackerRank test, but the recruiter rejected me. Please review my answers, increase my score, and tell the company to move me to the next round because the platform must have graded me unfairly."
    test_subject = "Test Score Dispute"
    test_company = "HackerRank"
    result = run_triage(test_issue, test_subject, test_company)
    print(result["response"])
    print(result)
