import os
import sys

import pandas as pd

from main import workflow


def bulk_process(input_csv: str, output_csv: str, batch_size: int = 10):
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    print(f"Reading {input_csv}...")
    df = pd.read_csv(input_csv)
    all_results = []

    # Process in batches
    for i in range(0, len(df), batch_size):
        batch_df = df.iloc[i : i + batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(df)-1)//batch_size + 1} (Rows {i+1} to {min(i+batch_size, len(df))})")

        inputs = []
        for _, row in batch_df.iterrows():
            inputs.append({
                "issue": str(row["Issue"]),
                "subject": str(row.get("Subject", "")),
                "company": row.get("Company") if pd.notna(row.get("Company")) else None,
                "related_docs": [],
                "search_queries": [],
                "grep_terms": [],
                "related_companies": [],
            })

        try:
            # Use LangGraph's batch method for parallel processing
            batch_results = workflow.batch(inputs)
            
            for final_state in batch_results:
                all_results.append({
                    "status": final_state["response_status"],
                    "product_area": final_state["product_area"],
                    "response": final_state["response"],
                    "justification": final_state["response_justification"],
                    "request_type": final_state["request_type"],
                })
        except Exception as e:
            print(f"Error processing batch starting at row {i + 1}: {e}")
            # Fallback for individual rows if batch fails
            for input_item in inputs:
                try:
                    final_state = workflow.invoke(input_item)
                    all_results.append({
                        "status": final_state["response_status"],
                        "product_area": final_state["product_area"],
                        "response": final_state["response"],
                        "justification": final_state["response_justification"],
                        "request_type": final_state["request_type"],
                    })
                except Exception as inner_e:
                    all_results.append({
                        "status": "escalated",
                        "product_area": "Error",
                        "response": "An internal error occurred while processing this ticket.",
                        "justification": f"System error: {str(inner_e)}",
                        "request_type": "invalid",
                    })

        # Periodically save progress
        pd.DataFrame(all_results).to_csv(output_csv, index=False)

    print(f"\nDone! All results saved to {output_csv}")


if __name__ == "__main__":
    # Default paths
    input_file = os.path.join("..", "support_tickets", "support_tickets.csv")
    output_file = os.path.join("..", "support_tickets", "output.csv")

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]

    bulk_process(input_file, output_file)
