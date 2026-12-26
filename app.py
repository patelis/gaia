import os
from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import pandas as pd
import requests
from langchain_core.messages import HumanMessage

from gaia.agent import build_agent
from gaia.session_rag import SessionDocStore
from gaia.utils import extract_final_answer, load_config

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


class BasicAgent:
    """GAIA evaluation wrapper managing lazy graph setup and per-task session stores."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        local_files_dir: str | Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.local_files_dir = local_files_dir
        self._config: dict | None = None
        self._agent = None

    def _ensure_initialized(self) -> None:
        if self._config is None:
            self._config = load_config(self.config_path)
        if self._agent is None:
            self._agent = build_agent(
                config_path=self.config_path,
                local_files_dir=self.local_files_dir,
            )

    @property
    def agent(self):
        self._ensure_initialized()
        return self._agent

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        self._ensure_initialized()
        assert self._config is not None
        assert self._agent is not None

        rag_cfg = self._config.get("session_rag", {})
        store = SessionDocStore(
            threshold_chars=rag_cfg.get("threshold_chars", 4000),
            chunk_size=rag_cfg.get("chunk_size", 700),
            chunk_overlap=rag_cfg.get("chunk_overlap", 100),
        )
        recursion_limit = self._config.get("graph", {}).get("recursion_limit", 30)

        try:
            response = self._agent.invoke(
                {
                    "messages": [HumanMessage(content=question)],
                    "task_id": task_id,
                    "file_name": file_name,
                    "file_path": "",
                    "file_error": "",
                    "final_answer": "",
                },
                config={
                    "configurable": {"session_store": store},
                    "recursion_limit": recursion_limit,
                },
            )
        finally:
            store.clear()

        fixed_answer = (response.get("final_answer") or "").strip()
        if not fixed_answer:
            messages = response.get("messages") or []
            last_content = str(getattr(messages[-1], "content", "") or "") if messages else ""
            fixed_answer = extract_final_answer(last_content) or "unknown"

        print(f"Agent returning answer for task {task_id}: {fixed_answer}")
        return fixed_answer


def run_and_submit_all(
    profile: gr.OAuthProfile | None,
) -> Iterator[tuple[str, pd.DataFrame | None]]:
    """Fetch questions, stream per-question progress, submit all answers, and display score."""
    space_id = os.getenv("SPACE_ID")

    if profile:
        username = f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        yield "Please Login to Hugging Face with the button.", None
        return

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    yield "Initializing GAIA agent...", None
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        yield f"Error initializing agent: {e}", None
        return

    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    yield f"Fetching evaluation questions from {questions_url}...", None
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
            print("Fetched questions list is empty.")
            yield "Fetched questions list is empty or invalid format.", None
            return
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        yield f"Error fetching questions: {e}", None
        return
    except requests.exceptions.JSONDecodeError as e:
        print(f"Error decoding JSON response from questions endpoint: {e}")
        yield f"Error decoding server response for questions: {e}", None
        return
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        yield f"An unexpected error occurred fetching questions: {e}", None
        return

    results_log: list[dict[str, str]] = []
    answers_payload: list[dict[str, str]] = []
    total = len(questions_data)
    print(f"Running agent on {total} questions...")

    for idx, item in enumerate(questions_data, start=1):
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name", "")
        if not task_id or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}")
            continue

        yield (
            f"Running question {idx}/{total} (task_id={task_id})...",
            pd.DataFrame(results_log) if results_log else None,
        )

        try:
            submitted_answer = agent(
                question_text, task_id=task_id, file_name=file_name
            )
            answers_payload.append(
                {"task_id": task_id, "submitted_answer": submitted_answer}
            )
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": submitted_answer,
                }
            )
        except Exception as e:
            print(f"Error running agent on task {task_id}: {e}")
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": f"AGENT ERROR: {e}",
                }
            )

        yield (
            f"Completed {idx}/{total} questions.",
            pd.DataFrame(results_log),
        )

    if not answers_payload:
        print("Agent did not produce any answers to submit.")
        yield "Agent did not produce any answers to submit.", pd.DataFrame(results_log)
        return

    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload,
    }
    status_update = (
        f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'..."
    )
    print(status_update)
    yield status_update, pd.DataFrame(results_log)

    print(f"Submitting {len(answers_payload)} answers to: {submit_url}")
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        yield final_status, pd.DataFrame(results_log)
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        print(status_message)
        yield status_message, pd.DataFrame(results_log)
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        print(status_message)
        yield status_message, pd.DataFrame(results_log)
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        print(status_message)
        yield status_message, pd.DataFrame(results_log)
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        print(status_message)
        yield status_message, pd.DataFrame(results_log)


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks UI for Hugging Face Spaces evaluation."""
    with gr.Blocks() as demo:
        gr.Markdown("# GAIA Benchmark Agent Evaluation Runner")
        gr.Markdown(
            """
            Sign in with Hugging Face and click **Run Evaluation & Submit All Answers** to fetch
            the benchmark questions, stream per-task progress as the LangGraph agent executes,
            submit all formatted answers, and view the official score.
            """
        )

        gr.LoginButton()

        run_button = gr.Button("Run Evaluation & Submit All Answers")

        status_output = gr.Textbox(
            label="Run Status / Submission Result", lines=5, interactive=False
        )
        results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

        run_button.click(
            fn=run_and_submit_all,
            outputs=[status_output, results_table],
        )
    return demo


def __getattr__(name: str):
    if name == "demo":
        return build_demo()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    print("\n" + "-" * 30 + " App Starting " + "-" * 30)
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID")

    if space_host_startup:
        print(f"SPACE_HOST found: {space_host_startup}")
        print(f"Runtime URL: https://{space_host_startup}.hf.space")
    else:
        print("SPACE_HOST environment variable not found (running locally).")

    if space_id_startup:
        print(f"SPACE_ID found: {space_id_startup}")
        print(f"Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(f"Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main")
    else:
        print("SPACE_ID environment variable not found (running locally).")

    print("-" * (60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for GAIA Agent Evaluation...")
    demo = build_demo()
    demo.launch(debug=True, share=False)
