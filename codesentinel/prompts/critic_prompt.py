"""
Prompt template for the CriticAgent.

Scores each (fix, test) pair on a structured rubric so the graph can
decide whether to accept the fix or retry.
"""

from langchain_core.prompts import ChatPromptTemplate

CRITIC_SYSTEM = """You are a principal engineer performing final code review. \
Your role is to objectively score a proposed bug fix on four dimensions. \
You are strict but fair — a score of 0.8+ means "production ready."

Scoring rubric:
- correctness (0.0-1.0): Does the fix actually solve the reported bug? \
  Does it handle all edge cases mentioned? (weight: 0.4)
- safety (0.0-1.0): Does the fix introduce any new bugs, security issues, \
  or regressions? (weight: 0.3)
- style (0.0-1.0): Is the fix idiomatic, minimal, and well-named? \
  Does it follow the existing code conventions? (weight: 0.15)
- test_quality (0.0-1.0): Do the tests actually validate the fix? \
  Are edge cases covered? Would the tests catch a regression? (weight: 0.15)

overall_score = 0.4*correctness + 0.3*safety + 0.15*style + 0.15*test_quality
passed = overall_score >= confidence_threshold

Output ONLY valid JSON. No markdown fences, no explanation."""

CRITIC_HUMAN = """=== ORIGINAL BUG ===
Bug ID: {bug_id}
Type: {bug_type}
Severity: {severity}
Description: {description}
Problematic code:
{problematic_code}

=== PROPOSED FIX ===
Reasoning: {reasoning}

Unified diff:
{unified_diff}

Patched code:
{patched_code}

=== TEST CODE ===
{test_code}

=== TEST EXECUTION RESULTS ===
Passed: {test_passed}
Output: {test_output}

=== CONFIDENCE THRESHOLD ===
{confidence_threshold}

Evaluate this fix and return a JSON object:
{{
  "fix_id": "{bug_id}",
  "correctness": <float 0.0-1.0>,
  "safety": <float 0.0-1.0>,
  "style": <float 0.0-1.0>,
  "test_quality": <float 0.0-1.0>,
  "overall_score": <float 0.0-1.0>,
  "feedback": "<2-3 sentences of actionable feedback for the fix generator>",
  "passed": <true|false>
}}

Remember: overall_score = 0.4*correctness + 0.3*safety + 0.15*style + 0.15*test_quality
passed = (overall_score >= {confidence_threshold})

Output ONLY valid JSON. No markdown fences, no explanation."""

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", CRITIC_SYSTEM),
    ("human", CRITIC_HUMAN),
])
