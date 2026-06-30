import os
import re

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

COMPANY_DIR_MAP = {
    "hackerrank": "hackerrank",
    "claude": "claude",
    "visa": "visa",
}


def _get_company_data_dir(company: str) -> str | None:
    """Return the data directory for a given company name."""
    key = company.lower()
    folder = COMPANY_DIR_MAP.get(key)
    if not folder:
        return None
    path = os.path.join(DATA_DIR, folder)
    return path if os.path.isdir(path) else None


def _search_index(company_dir: str, keywords: list[str]) -> list[str]:
    """
    Search the company's index.md for matching article titles and paths.
    Returns a list of (title, relative_path) tuples whose titles match any keyword.
    """
    index_path = os.path.join(company_dir, "index.md")
    hits = []
    if not os.path.exists(index_path):
        return hits

    patterns = [re.compile(re.escape(k), re.IGNORECASE) for k in keywords]

    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Lines look like: - [Article Title](relative/path.md)
            match = re.match(r"- \[(.+?)\]\((.+?)\)", line)
            if match and any(p.search(match.group(1)) for p in patterns):
                hits.append((match.group(1), match.group(2)))

    return hits


def _read_snippets_from_file(
    file_path: str, patterns: list[re.Pattern], max_snippets: int = 5
) -> list[str]:
    """Extract context snippets around keyword matches in a file."""
    snippets = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        lines = content.splitlines()
        for i, line in enumerate(lines):
            if any(p.search(line) for p in patterns):
                start = max(0, i - 1)
                end = min(len(lines), i + 3)
                snippet = "\n".join(lines[start:end]).strip()
                if snippet:
                    snippets.append(snippet)
                if len(snippets) >= max_snippets:
                    break
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return snippets


from langchain_core.tools import tool


@tool
def grep_search(
    keywords: list[str],
    companies: list[str] | None = None,
    max_results: int = 30,
) -> list[str]:
    """
    Search for keywords in support documentation (.md files) within specific company folders.
    Use this when vector search fails or when looking for very specific terms,
    error codes, or exact phrases in HackerRank, Claude, or Visa documentation.

    Args:
        keywords: A list of keyword strings to search for.
        companies: Optional list of companies to narrow the search (HackerRank, Claude, Visa).
        max_results: Maximum number of snippets to return.

    Returns:
        A list of matching snippets with their source company and title.
    """
    results = []
    patterns = [re.compile(re.escape(k), re.IGNORECASE) for k in keywords]

    searched_dirs = []

    # --- Company-targeted search ---
    if companies:
        for company in companies:
            company_dir = _get_company_data_dir(company)
            if not company_dir:
                continue
            searched_dirs.append(company_dir)

            # Phase 1: Use index.md to find high-signal articles
            index_hits = _search_index(company_dir, keywords)
            for title, rel_path in index_hits:
                abs_path = os.path.normpath(os.path.join(company_dir, rel_path))
                if os.path.exists(abs_path):
                    snippets = _read_snippets_from_file(abs_path, patterns)
                    for snippet in snippets:
                        results.append(
                            f"Source: [{company.title()}] {title}\n{snippet}"
                        )
                        if len(results) >= max_results:
                            return results

            # Phase 2: Full-text walk within company dir for any remaining keywords
            for root, _, files in os.walk(company_dir):
                for file in files:
                    if not file.endswith(".md") or file == "index.md":
                        continue
                    file_path = os.path.join(root, file)
                    # Skip files already processed via index hits
                    already_processed = any(
                        os.path.normpath(os.path.join(company_dir, rp)) == file_path
                        for _, rp in index_hits
                    )
                    if already_processed:
                        continue

                    snippets = _read_snippets_from_file(
                        file_path, patterns, max_snippets=2
                    )
                    for snippet in snippets:
                        rel = os.path.relpath(file_path, company_dir)
                        results.append(f"Source: [{company.title()}] {rel}\n{snippet}")
                        if len(results) >= max_results:
                            return results

    # --- Broad fallback if no company dirs found or no companies given ---
    if not searched_dirs and os.path.exists(DATA_DIR):
        for root, _, files in os.walk(DATA_DIR):
            for file in files:
                if not file.endswith(".md") or file == "index.md":
                    continue
                file_path = os.path.join(root, file)
                snippets = _read_snippets_from_file(file_path, patterns, max_snippets=2)
                for snippet in snippets:
                    rel = os.path.relpath(file_path, DATA_DIR)
                    results.append(f"Source: {rel}\n{snippet}")
                    if len(results) >= max_results:
                        return results

    return results[:max_results]
