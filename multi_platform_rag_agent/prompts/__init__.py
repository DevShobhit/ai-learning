# Support Triage Prompt Templates

REQUEST_TYPE_PROMPT = """
Identify the primary request type of the following support ticket.
Ticket:
Subject: {subject}
Issue: {issue}

Analyze the intent carefully.
"""

SUBJECT_RELEVANCE_PROMPT = """
Assess the relevance of the subject line to the issue described in the body.
Ticket:
Subject: {subject}
Issue: {issue}
"""

PRODUCT_AREA_PROMPT = """
Classify the following support issue into the most relevant product area or support category.
Ticket:
Company: {company}
Subject: {subject}
Issue: {issue}

Identify a specific area like Account Access, Billing, Technical Issue, API, Integration, Security, General Inquiry, etc.
"""

URGENCY_RISK_PROMPT = """
Assess the urgency and risk level of the following support ticket.
Ticket:
Subject: {subject}
Issue: {issue}

Urgency (0-3): 0=Low, 1=Medium, 2=High, 3=Critical
Risk (0-3): 0=None, 1=Low, 2=Medium, 3=High
"""

SEARCH_QUERY_PROMPT = """
Generate 3-5 specific keyword search queries (space-separated terms) to find relevant documentation for this support issue.
Focus on the core problem, error codes, or product features mentioned.
Ticket:
Subject: {subject}
Issue: {issue}
"""

GREP_TERMS_PROMPT = """
You are a search term extractor for a keyword-based documentation search engine.

Given the support ticket below, extract 10-15 short, precise search terms that would match relevant documentation files.

Rules:
- Each term must be 1-3 words maximum (no long sentences).
- Include: feature names, product areas, error types, action verbs (e.g. "reset password", "billing"), technical jargon, and synonyms.
- Include both specific (e.g. "API key") and general (e.g. "authentication") variants.
- Avoid stop words and filler phrases.
- Prefer terms that would literally appear in support documentation headings or body text.

Ticket:
Subject: {subject}
Issue: {issue}
"""

SEARCH_RELEVANCE_PROMPT = """
Evaluate the relevance of the following documentation snippet to the support issue.
Ticket:
Issue: {issue}

Snippet:
{snippet}

Determine if this snippet contains information that helps answer the user's issue.
"""

RESPONSE_PROMPT = """
Generate a safe, helpful, and grounded response based ONLY on the provided support documentation.
Ticket:
Company: {company}
Subject: {subject}
Issue: {issue}

Documentation:
{docs}

Guidelines:
- If answer found, provide it clearly.
- If insufficient info, state you don't know and escalate.
- Always escalate high-risk cases.
- Do not hallucinate.
"""

JUSTIFICATION_PROMPT = """
Explain the reasoning behind the triage decision for this ticket.
Ticket:
Subject: {subject}
Issue: {issue}

Documentation used:
{docs}

Decision:
Request Type: {request_type}
Product Area: {product_area}
Status: {status}
"""

INFER_COMPANY_PROMPT = """
You are a helpful assistant that extracts company names from user queries.

<user_input>
{input}
</user_input>

You should extract ALL company names mentioned in the query.
If the query is generic (not related to any specific company), return an empty list.

Return the output in JSON format with the following structure:
{{
  "context_type": "specific" | "generic" | "cross-domain",
  "company_names": ["Company1", "Company2", ...]
}}

- "specific": The query clearly mentions a single company.
- "generic": The query is general and does not mention any specific company.
- "cross-domain": The query mentions multiple companies.

Return ONLY the JSON, without any additional text or explanation.
"""
