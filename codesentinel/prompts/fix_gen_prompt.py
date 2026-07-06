"""
Prompt template for the FixGeneratorAgent.

Uses chain-of-thought reasoning to generate a minimal, correct fix
for each detected bug as a unified diff.
"""

from langchain_core.prompts import ChatPromptTemplate

FIX_GEN_SYSTEM = """You are an expert software engineer who writes precise, minimal \
bug fixes. Your fixes:
- Address the root cause, not symptoms
- Are minimal (change as few lines as possible)
- Do not introduce new bugs or style changes unrelated to the fix
- Include the complete corrected function/block (not just the changed line)
- Are expressed as a unified diff (--- original / +++ patched format)

You think step by step before generating the fix:
1. Understand the root cause of the bug
2. Consider all fix options and their trade-offs
3. Choose the minimal correct fix
4. Generate the unified diff

Output ONLY valid JSON. No markdown fences, no explanation."""

FIX_GEN_HUMAN = """=== BUG REPORT ===
Bug ID: {bug_id}
File: {file_path}
Lines: {line_start}-{line_end}
Type: {bug_type}
Severity: {severity}
Description: {description}
Problematic code:
{problematic_code}
Hint: {suggested_fix_hint}

=== SURROUNDING CODE CONTEXT (±20 lines) ===
{surrounding_context}

=== SIMILAR FIXED PATTERNS FROM REPOSITORY ===
{retrieved_context}

Think step by step:
1. What is the ROOT CAUSE of this bug?
2. What are the possible fixes?
3. Which fix is minimal and correct?

Then output a JSON object:
{{
  "bug_id": "{bug_id}",
  "reasoning": "<your step-by-step analysis of the bug and chosen fix>",
  "original_code": "<the exact code to be replaced (complete function or block)>",
  "patched_code": "<the complete corrected code>",
  "unified_diff": "<unified diff in standard format: --- a/file\\n+++ b/file\\n@@ ... @@\\n-old\\n+new>",
  "confidence_hint": <float 0.0-1.0>
}}

Few-shot example:
{{
  "bug_id": "bug_auth_0",
  "reasoning": "Root cause: == operator for string comparison allows timing attacks. Python's == exits early on first mismatch, leaking timing info. Fix: use hmac.compare_digest() which always takes constant time. This is minimal and correct.",
  "original_code": "def verify_token(user_token, stored_token):\\n    return user_token == stored_token",
  "patched_code": "import hmac\\n\\ndef verify_token(user_token, stored_token):\\n    return hmac.compare_digest(user_token.encode(), stored_token.encode())",
  "unified_diff": "--- a/auth.py\\n+++ b/auth.py\\n@@ -1,2 +1,4 @@\\n+import hmac\\n+\\n def verify_token(user_token, stored_token):\\n-    return user_token == stored_token\\n+    return hmac.compare_digest(user_token.encode(), stored_token.encode())",
  "confidence_hint": 0.95
}}

Output ONLY valid JSON. No markdown fences, no explanation."""

fix_gen_prompt = ChatPromptTemplate.from_messages([
    ("system", FIX_GEN_SYSTEM),
    ("human", FIX_GEN_HUMAN),
])

# Stricter retry prompt used when the first attempt produces an unparseable response
FIX_GEN_RETRY_HUMAN = FIX_GEN_HUMAN + """

IMPORTANT: Your previous response could not be parsed. You MUST output ONLY a single
valid JSON object. Do NOT use markdown code fences (```). Do NOT add any text before
or after the JSON. The first character of your response must be {{ and the last must be }}."""

fix_gen_retry_prompt = ChatPromptTemplate.from_messages([
    ("system", FIX_GEN_SYSTEM),
    ("human", FIX_GEN_RETRY_HUMAN),
])
