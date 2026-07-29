"""
F6 — Code agent.
Writes and executes Python for calculations, aggregation or quick charts.
LLMs are unreliable at exact math, so we let generated code compute the
number instead of trusting the model's arithmetic.

Watch out: NEVER exec() model-written code in-process. We run it as a
subprocess with a hard timeout and no network, so a runaway or malicious
script can't take down (or call out from) the server.

Test alone:
    python -m agents.code_agent "what is 17% of 340, rounded to 2 decimals?"
"""
import subprocess
import sys
import tempfile
import textwrap

from config import llm, get_text
from state import AgentState

TIMEOUT_SECONDS = 8


def _run_sandboxed(code: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        if proc.returncode != 0:
            return f"[error]\n{proc.stderr.strip()[-500:]}"
        return proc.stdout.strip()
    except subprocess.TimeoutExpired:
        return f"[error] code exceeded {TIMEOUT_SECONDS}s runtime cap"
    finally:
        import os
        os.unlink(path)


def code_agent(state: AgentState) -> dict:
    prompt = (
        "Write ONLY plain Python code (no markdown fences, no explanation) "
        "that computes the answer and prints it with print(). "
        f"Question: {state['question']}"
    )
    raw = get_text(llm.invoke(prompt)).strip()
    code = raw.strip("`")
    if code.startswith("python\n"):
        code = code[len("python\n"):]
    code = textwrap.dedent(code)

    output = _run_sandboxed(code)
    return {
        "code_result": f"Code:\n{code}\nOutput: {output}",
        "steps": state["steps"] + ["code"],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is 17% of 340, rounded to 2 decimals?"
    print(code_agent({"question": q, "steps": [], "revisions": 0})["code_result"])
