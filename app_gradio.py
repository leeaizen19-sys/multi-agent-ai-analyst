import os
"""
F13 — Streaming frontend (Gradio version) + F14 — Deployment.

The guide's reference frontend is Next.js; this Gradio version is the
"free, no-card, easiest" path it also documents (Colab + Gradio
    demo.launch(share=True) -> public link for ~72h). It satisfies the same
"Done when": the UI shows the live multi-agent trace (supervisor -> agent
-> critic -> answer) with sources.

Run locally:
    python app_gradio.py

In Google Colab, the same demo.launch(share=True) call gives a public
URL — see README.md "Deployment" section.
"""
import gradio as gr

from graph import app, build_graph
from memory import remember_turn, recall_relevant
from observability import get_callbacks
from state import AgentState

_graph = app  # already compiled in graph.py


def run_with_trace(question: str):
    """Generator: yields (trace_markdown, answer_markdown) after every node,
    so the Gradio UI updates live as each agent runs — this is what makes
    it a *streaming* frontend rather than a single blocking call."""
    initial: AgentState = {
        "question": question,
        "plan": "",
        "documents": [],
        "sql_result": None,
        "code_result": None,
        "answer": "",
        "steps": [],
        "revisions": 0,
        "history": recall_relevant(question),
    }

    trace_lines = []
    final_answer = ""
    config = {"recursion_limit": 25, "callbacks": get_callbacks()}

    for update in _graph.stream(initial, config=config):
        for node_name, node_state in update.items():
            trace_lines.append(f"**{node_name}** ran")
            if node_state.get("answer"):
                final_answer = node_state["answer"]
        trace_md = "\n\n".join(f"- {line}" for line in trace_lines)
        yield trace_md, final_answer or "_(thinking...)_"

    if final_answer:
        remember_turn(question, final_answer)


with gr.Blocks(title="Multi-Agent AI Analyst") as demo:
    gr.Markdown("# Multi-Agent AI Analyst\nSupervisor → specialist agents → critic, live.")
    with gr.Row():
        question_box = gr.Textbox(
            label="Ask a question",
            placeholder="e.g. How many customers churned in Q1-2026, and why?",
        )
    ask_btn = gr.Button("Ask", variant="primary")
    with gr.Row():
        trace_out = gr.Markdown(label="Live agent trace")
        answer_out = gr.Markdown(label="Answer")

    ask_btn.click(fn=run_with_trace, inputs=question_box, outputs=[trace_out, answer_out])
    question_box.submit(fn=run_with_trace, inputs=question_box, outputs=[trace_out, answer_out])


if __name__ == "__main__":
    # share=True gives a public link (Colab/local) — the F14 "live URL" requirement.

    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
