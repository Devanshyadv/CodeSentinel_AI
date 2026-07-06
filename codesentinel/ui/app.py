"""
Streamlit UI for CodeSentinel.

Provides a 6-tab dashboard for monitoring the multi-agent pipeline:
  1. Agent Trace    — step-by-step agent execution timeline
  2. Bugs Found     — detected bugs table with severity badges
  3. Fixes          — side-by-side diff viewer per fix
  4. Tests          — generated test code with pass/fail indicator
  5. Critic Scores  — radar chart of scores per fix (Plotly)
  6. PR             — PR URL and summary when complete

Run with:
    streamlit run codesentinel/ui/app.py
"""

from __future__ import annotations

import time

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CodeSentinel",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _api(path: str, method: str = "GET", json: dict | None = None):
    try:
        if method == "POST":
            r = requests.post(f"{API_BASE}{path}", json=json, timeout=10)
        else:
            r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to CodeSentinel API at http://localhost:8000. Is the API running?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def _severity_badge(severity: str) -> str:
    colors = {
        "critical": "🔴",
        "high": "🟠",
        "medium": "🟡",
        "low": "🟢",
    }
    return colors.get(severity.lower(), "⚪") + f" {severity.upper()}"


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🔍 CodeSentinel")
    st.caption("Multi-Agent AI Code Review")
    st.divider()

    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
        key="repo_url_input",
    )
    max_files = st.slider("Max files to review", min_value=1, max_value=10, value=5)

    analyze_btn = st.button("🚀 Analyze Repository", type="primary", use_container_width=True)

    if analyze_btn and repo_url:
        with st.spinner("Submitting job..."):
            result = _api("/analyze", method="POST", json={"repo_url": repo_url, "max_files": max_files})
            if result:
                st.session_state["job_id"] = result["job_id"]
                st.session_state["status"] = "pending"
                st.session_state["results"] = None
                st.success(f"Job submitted: `{result['job_id'][:8]}...`")

    st.divider()

    # Job status indicator
    job_id = st.session_state.get("job_id")
    if job_id:
        st.caption(f"Job ID: `{job_id[:16]}...`")
        status_data = _api(f"/status/{job_id}")
        if status_data:
            status = status_data.get("status", "unknown")
            st.session_state["status"] = status

            color = {"pending": "🟡", "running": "🔵", "completed": "🟢", "failed": "🔴"}.get(status, "⚪")
            st.markdown(f"**Status**: {color} {status.upper()}")
            st.caption(f"Agent: {status_data.get('current_agent', '')}")
            st.caption(f"Progress: {status_data.get('progress', '')}")
            st.caption(f"Elapsed: {status_data.get('elapsed_seconds', 0):.0f}s")

            if status in ("running", "pending"):
                st.rerun()  # Auto-refresh while running

        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()


# ── Load results ──────────────────────────────────────────────────────────────

results_data = None
job_id = st.session_state.get("job_id")
if job_id and st.session_state.get("status") in ("completed", "failed", "running"):
    raw = _api(f"/results/{job_id}")
    if raw:
        results_data = raw.get("results") or raw.get("partial_results") or {}
        st.session_state["results"] = results_data


# ── Main area ─────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🗂 Agent Trace",
    "🐛 Bugs Found",
    "🔧 Fixes",
    "🧪 Tests",
    "📊 Critic Scores",
    "🔗 PR",
])

# ── Tab 1: Agent Trace ────────────────────────────────────────────────────────
with tab1:
    st.header("Agent Execution Trace")
    if not results_data:
        st.info("Submit a repository to see the agent trace.")
    else:
        timings = results_data.get("agent_timings", {})
        agents = ["planner", "code_analyzer", "fix_generator", "test_writer", "critic", "pr_creator"]

        for agent in agents:
            secs = timings.get(agent)
            with st.expander(f"**{agent.replace('_', ' ').title()}**" + (f" — {secs:.1f}s" if secs else " — pending")):
                if agent == "planner":
                    task_graph = results_data.get("task_graph", [])
                    if task_graph:
                        st.write(f"Selected **{len(task_graph)}** files for review:")
                        for t in task_graph:
                            st.markdown(f"- `{t.get('file_path')}` — priority {t.get('priority')}: {t.get('reason', '')}")
                elif agent == "code_analyzer":
                    bugs = results_data.get("detected_bugs", [])
                    st.write(f"Detected **{len(bugs)}** bugs.")
                elif agent == "fix_generator":
                    fixes = results_data.get("proposed_fixes", [])
                    st.write(f"Generated **{len(fixes)}** fixes.")
                elif agent == "test_writer":
                    tests = results_data.get("generated_tests", [])
                    st.write(f"Wrote **{len(tests)}** test files.")
                elif agent == "critic":
                    scores = results_data.get("critic_scores", [])
                    st.write(f"Scored **{len(scores)}** fixes.")
                elif agent == "pr_creator":
                    pr_url = results_data.get("pr_url")
                    if pr_url:
                        st.success(f"PR created: {pr_url}")
                    else:
                        st.warning("No PR created.")

        error = results_data.get("error")
        if error:
            st.error(f"Pipeline error: {error}")

# ── Tab 2: Bugs Found ─────────────────────────────────────────────────────────
with tab2:
    st.header("Detected Bugs")
    bugs = (results_data or {}).get("detected_bugs", [])
    if not bugs:
        st.info("No bugs detected yet. Run the analyzer first.")
    else:
        st.metric("Total bugs", len(bugs))

        # Summary metrics
        sev_counts = {}
        for b in bugs:
            s = b.get("severity", "unknown")
            sev_counts[s] = sev_counts.get(s, 0) + 1

        cols = st.columns(4)
        for i, sev in enumerate(["critical", "high", "medium", "low"]):
            cols[i].metric(sev.capitalize(), sev_counts.get(sev, 0))

        st.divider()

        for bug in bugs:
            severity = bug.get("severity", "")
            sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")
            with st.expander(f"{sev_icon} `{bug.get('bug_id', '')}` — {bug.get('file_path', '')}:{bug.get('line_start', '')}"):
                col1, col2 = st.columns([3, 1])
                col1.markdown(f"**Description**: {bug.get('description', '')}")
                col2.markdown(f"**Type**: `{bug.get('bug_type', '')}`")
                col2.markdown(f"**Severity**: {_severity_badge(severity)}")
                st.code(bug.get("problematic_code", ""), language="python")
                if bug.get("suggested_fix_hint"):
                    st.info(f"💡 Hint: {bug.get('suggested_fix_hint')}")

# ── Tab 3: Fixes ──────────────────────────────────────────────────────────────
with tab3:
    st.header("Proposed Fixes")
    fixes = (results_data or {}).get("proposed_fixes", [])
    scores = (results_data or {}).get("critic_scores", [])
    score_map = {s.get("fix_id"): s for s in scores}

    if not fixes:
        st.info("No fixes generated yet.")
    else:
        for fix in fixes:
            bug_id = fix.get("bug_id", "")
            score = score_map.get(bug_id, {})
            passed = score.get("passed", False)
            icon = "✅" if passed else "⚠️"

            with st.expander(f"{icon} `{bug_id}` — score: {score.get('overall_score', 0.0):.2f}"):
                st.markdown(f"**Reasoning**: {fix.get('reasoning', '')[:500]}")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original code**")
                    st.code(fix.get("original_code", ""), language="python")
                with col2:
                    st.markdown("**Patched code**")
                    st.code(fix.get("patched_code", ""), language="python")
                with st.expander("Unified diff"):
                    st.code(fix.get("unified_diff", ""), language="diff")

# ── Tab 4: Tests ──────────────────────────────────────────────────────────────
with tab4:
    st.header("Generated Tests")
    tests = (results_data or {}).get("generated_tests", [])
    if not tests:
        st.info("No tests generated yet.")
    else:
        for test in tests:
            fix_id = test.get("fix_id", "")
            passed = test.get("passed", False)
            icon = "✅" if passed else "❌"
            with st.expander(f"{icon} `{fix_id}` — {test.get('file_path', '')}"):
                st.markdown(f"**Status**: {'PASSED' if passed else 'FAILED'}")
                if test.get("test_output"):
                    with st.expander("Test output"):
                        st.code(test.get("test_output", ""), language="text")
                st.code(test.get("test_code", ""), language="python")

# ── Tab 5: Critic Scores ──────────────────────────────────────────────────────
with tab5:
    st.header("Critic Evaluation Scores")
    scores = (results_data or {}).get("critic_scores", [])
    if not scores:
        st.info("No scores yet.")
    else:
        try:
            import plotly.graph_objects as go  # noqa: PLC0415

            for score in scores:
                fix_id = score.get("fix_id", "")
                categories = ["Correctness", "Safety", "Style", "Test Quality"]
                values = [
                    score.get("correctness", 0),
                    score.get("safety", 0),
                    score.get("style", 0),
                    score.get("test_quality", 0),
                ]
                # Close the radar chart
                categories_closed = categories + [categories[0]]
                values_closed = values + [values[0]]

                fig = go.Figure(data=go.Scatterpolar(
                    r=values_closed,
                    theta=categories_closed,
                    fill="toself",
                    name=fix_id,
                    line_color="rgba(0, 150, 255, 0.8)",
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    title=f"{fix_id} — Overall: {score.get('overall_score', 0):.2f}",
                    showlegend=False,
                    margin=dict(t=60, b=20, l=20, r=20),
                    height=350,
                )
                st.plotly_chart(fig, use_container_width=True)
                if score.get("feedback"):
                    st.info(f"💬 Feedback: {score.get('feedback')}")
                st.divider()

        except ImportError:
            st.warning("Plotly not installed. Showing raw scores instead.")
            for score in scores:
                st.json(score)

# ── Tab 6: PR ─────────────────────────────────────────────────────────────────
with tab6:
    st.header("Pull Request")
    pr_url = (results_data or {}).get("pr_url")
    if not pr_url:
        status = st.session_state.get("status", "idle")
        if status in ("pending", "running"):
            st.info("PR will be created once the pipeline completes.")
        else:
            st.warning("No PR was created. Possible reasons: no GITHUB_TOKEN configured, no fixes passed the critic threshold, or this is a dry run.")
    else:
        st.success("Pull request created successfully!")
        st.markdown(f"### [Open PR →]({pr_url})")
        st.markdown(f"`{pr_url}`")

        if results_data:
            bugs = results_data.get("detected_bugs", [])
            fixes = results_data.get("proposed_fixes", [])
            scores = results_data.get("critic_scores", [])
            st.markdown("---")
            st.markdown(f"- **Bugs fixed**: {len(fixes)}")
            st.markdown(f"- **Bugs detected**: {len(bugs)}")
            passed = sum(1 for s in scores if s.get("passed"))
            st.markdown(f"- **High confidence fixes**: {passed}/{len(scores)}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("CodeSentinel v0.1.0 — Multi-Agent AI Code Review System | Built with LangGraph + Ollama")
