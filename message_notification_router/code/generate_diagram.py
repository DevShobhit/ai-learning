"""
code/generate_diagram.py - Generate a Mermaid diagram of the router graph.

Usage:
    uv run python code/generate_diagram.py
    uv run python code/generate_diagram.py --output docs/router_graph.mmd

Reads the compiled LangGraph StateGraph and writes its Mermaid representation
to a .mmd file for viewing in any Mermaid renderer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def generate_mermaid_diagram(output_path: str = "router_graph.mmd") -> str:
    """Build the router graph and write its Mermaid representation to a file."""
    from graph.builder import build_pipeline

    app = build_pipeline()
    mermaid_code = app.get_graph().draw_mermaid()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(mermaid_code, encoding="utf-8")
    print(f"Mermaid diagram written to {out} ({len(mermaid_code)} chars)")
    return mermaid_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mermaid diagram for the router graph.")
    parser.add_argument(
        "--output", "-o",
        default="router_graph.mmd",
        help="Output path for the .mmd file (default: router_graph.mmd)",
    )
    args = parser.parse_args()
    generate_mermaid_diagram(args.output)


if __name__ == "__main__":
    main()
