# Support Triage Agent

This is a modular AI agent built with **LangGraph** to triage support tickets for HackerRank, Claude, and Visa.

## Architecture Overview

The agent uses a directed acyclic graph (DAG) to process support tickets through several stages:
1.  **Analysis**: Classifies the request type, product area, urgency, risk, and identifies the relevant company context.
2.  **Retrieval**: Performs parallel retrieval using both Vector Search and Keyword Search (Grep) across the provided support corpus.
3.  **Validation**: Evaluates the relevance of retrieved documents to the user's issue.
4.  **Generation**: Produces a grounded response or escalates based on risk scores and document availability.

### Modular Structure

-   `main.py`: Entry point for running the triage process and generating graph visualizations.
-   `graph.py`: Defines the LangGraph workflow, nodes, and conditional edges.
-   `schema.py`: Contains Pydantic models for structured output and the `GraphState` definition.
-   `nodes/`: Contains the implementation of graph nodes:
    -   `analysis.py`: Ticket classification and company context inference.
    -   `retrieval.py`: Vector and keyword retrieval logic.
    -   `response.py`: Generation of user-facing responses and justifications.
    -   `base.py`: Structural utility nodes.
-   `prompts/`: A package containing specialized prompt templates for each stage.
-   `embeddings_generators_and_retrievers.py`: Logic for vector database setup and retrieval.
-   `search_utils.py`: Keyword-based search implementation.

## Design Patterns

-   **Modular Monolith**: Code is organized into functional modules while remaining in a single repository for easy management during the hackathon.
-   **Structured Output**: Uses Pydantic models with LLM structured output for reliable classification and metadata extraction.
-   **Parallel Execution**: LangGraph allows for parallel execution of analysis and retrieval branches, improving performance.
-   **Fallback Heuristics**: Nodes include try-except blocks and fallback logic (e.g., keyword search if vector search fails) to ensure robustness.
-   **Separation of Concerns**: State definition, graph logic, and node implementations are isolated in separate files.

## Installation

1.  **Prerequisites**: Ensure you have Python 3.9+ installed.
2.  **Environment Setup**:
    ```bash
    cp .env.example .env
    # Add your API keys (OPENAI_API_KEY, etc.) to .env
    ```
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    # OR using uv
    uv sync
    ```

## Usage

### CLI Chatbot
Interact with the agent via a terminal interface:
```bash
python cli_agent.py
```

### Bulk Processing
Process a CSV file of support tickets:
```bash
python bulk_process.py [input.csv] [output.csv]
```

### Embedding Management
Generate or regenerate embeddings for a specific company:
```bash
python manage_embeddings.py -c [company_name] -p [provider_name] [--force]
```
Supported providers: `huggingface`, `openrouter`, `google`.

> [!NOTE]
> Ensure you have the corresponding API keys in your `.env` file (`OPENROUTER_API_KEY`, `GOOGLE_API_KEY`).

### Visualization
Generate a Mermaid diagram of the agent's workflow:
```bash
python main.py
```
This will produce a `graph.mmd` file in the current directory.

## Safety and Grounding

-   **Risk Assessment**: The agent assesses a `risk_score` for every ticket. High-risk issues (Score >= 3) are automatically escalated.
-   **Grounding**: Responses are generated using ONLY the retrieved documentation. If no relevant info is found, the agent escalates instead of hallucinating.
-   **Escalation Heuristics**: The agent escalates sensitive topics like billing, fraud, and account access if documentation is insufficient.
