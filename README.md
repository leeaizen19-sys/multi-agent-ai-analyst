# Multi-Agent AI Analyst — starter implementation

This is a working scaffold for the **Multi-Agent AI Analyst** capstone
(supervisor + 4 specialist agents + critic + memory + evaluation +
observability + deployed frontend), built to match the project guide's
14 features (F1–F14). $0 cost, no credit card — same free services the
guide recommends (Gemini, embedded Qdrant, Tavily, Langfuse, Colab/Gradio).

**Read this before you submit anything.** This code is a correct,
runnable starting point — not a finished, graded submission. You still
need to: run it with your own keys, verify each "Done when" yourself,
extend the test set, and write your own error analysis. Don't submit it
unmodified and unverified.

## 0. What's here vs. what you must still do

| Done for you | You still need to |
|---|---|
| All 14 features have working code (F1–F14) | Get your **own** free API keys and test every feature live |
| Sample documents + sample SQL database | Optionally swap in your own real dataset/documents |
| Gradio streaming frontend + deploy script | Decide: keep Gradio, or build the Next.js UI the guide shows |
| Evaluation harness + a 10-question test set | Expand/adjust the test set, run it, and interpret the results |
| Read-only SQL guard + sandboxed code agent | Confirm these actually block unsafe queries/code on your machine |
| README + folder structure | Fill in the "Required visuals" and "Error analysis" for submission |

**Honest note on F13:** the guide's reference frontend is Next.js. This
repo ships a **Gradio** streaming UI instead — it satisfies the same
"Done when" (live trace: supervisor → agent → critic → answer) and is
explicitly listed in the guide as the free, no-card, easiest deployment
path. If your rubric requires Next.js specifically, ask your mentor
whether Gradio is acceptable, or use this backend under a Next.js UI
that calls `graph.ask()` via a small FastAPI wrapper.

## 1. Setup

```bash
# 1. Get your OWN free keys (see table in the guide):
#    - Gemini:  https://aistudio.google.com/apikey   (required)
#    - Tavily:  https://tavily.com                    (optional, F4)
#    - Langfuse: https://cloud.langfuse.com            (optional, F12)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure keys
cp .env.example .env
# edit .env and paste in your own keys

# 4. Build the sample database and vector store
python db/init_db.py
python ingestion.py
```

## 2. Build & test order (matches the guide's phases)

Test each piece alone before running the full graph — this makes it
much easier to find a bug later.

```bash
# Phase 1 — foundation
python ingestion.py                       # F2: check chunks + similarity search

# Phase 2 — specialist agents, one at a time
python -m agents.retriever "why are customers churning?"      # F3
python -m agents.web "digital banking churn trends 2026"      # F4 (skips if no Tavily key)
python -m agents.data_sql "how many customers churned in Q1-2026?"  # F5
python -m agents.code_agent "what is 17% of 340?"              # F6

# Phase 3 — orchestration
python -m agents.supervisor "how many customers churned last quarter?"  # F7
python -m agents.critic                                                 # F8
python graph.py "How many customers churned in Q1-2026, and why?"       # F9, end-to-end

# Phase 4 — memory & evaluation
python -m evaluation.eval                 # F10 (via graph) + F11
python -m evaluation.eval --no-critic     # for the "with vs without critic" table

# Phase 5 — observability, frontend, deploy
python app_gradio.py                      # F12 tracing (if Langfuse keys set) + F13/F14
```

## 3. Deployment (F14)

**Easiest — Google Colab (no card, no server):**
1. Upload this whole folder to Colab (or `git clone` your repo).
2. `!pip install -r requirements.txt`
3. Create `.env` in Colab with your keys (or use `os.environ[...] = "..."` in a cell — don't print it).
4. Run `!python db/init_db.py && python ingestion.py`
5. Run `app_gradio.py`'s content in a cell, ending with `demo.launch(share=True)` — you'll get a public link for ~72h.

**Always-on:** deploy the backend (this repo) to Render (free tier, no
card) and, if you build the Next.js UI, deploy it to Vercel. Render's
free tier is 512MB RAM — keep using Gemini's API embeddings (already the
default here), not a local embedding model.

## 4. Required visuals for submission (per the rubric)

- [ ] Screenshot of the supervisor multi-agent graph (you can render it: `app.get_graph().draw_mermaid_png()` in `graph.py`, or draw it by hand from the wiring in `build_graph()`).
- [ ] Screenshot of a live multi-agent trace in the frontend (`app_gradio.py`) for a multi-part question.
- [ ] Screenshot of a Langfuse trace for one complex question (needs `LANGFUSE_*` keys set).
- [ ] The evaluation metrics table, run with vs. without the critic (`python -m evaluation.eval` and `--no-critic`).

## 5. Error analysis (per the rubric)

After running `evaluation/eval.py`, pick 3 questions with the lowest
`judge_score` in `evaluation/eval_results.csv`. For each, trace which
agent failed (check the `steps`/trace) and write one sentence on the fix
— e.g. "supervisor routed to `data` instead of `retriever`; fix: add an
example of a document-style question to the router prompt."

## 6. Project structure

```
config.py            F1 — keys, LLM, embeddings, Qdrant client
state.py              F1 — shared AgentState
ingestion.py           F2 — load/chunk/embed documents into Qdrant
db/init_db.py           creates the sample SQLite database
agents/
  retriever.py         F3
  web.py                F4
  data_sql.py            F5 (read-only guard)
  code_agent.py           F6 (sandboxed subprocess, timeout cap)
  supervisor.py            F7
  critic.py                 F8 (+ answer drafting)
graph.py                     F9 — LangGraph wiring, ask() entrypoint
memory.py                     F10 — long-term memory
evaluation/
  test_questions.json         10-question test set
  eval.py                      F11 — RAGAS + LLM-judge
observability.py                F12 — Langfuse callbacks
app_gradio.py                    F13/F14 — streaming UI + deploy
data/sample_docs/                 sample documents for the retriever
```
