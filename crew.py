"""
crew.py
────────
DevSquadCrew — the central orchestrator.

CrewAI 1.x changes vs 0.x:
  - max_rpm removed from Crew() constructor; rate limiting handled by LiteLLM
  - crew.kickoff() returns a CrewOutput object with a .raw attribute
  - memory=False is still valid
  - Process.sequential still works identically
"""

import os
import time
from pathlib import Path
from datetime import datetime

from crewai import Crew, Process
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from agents import (
    build_project_manager,
    build_developer,
    build_code_reviewer,
    build_qa_tester,
)
from tasks import build_tasks
from tools.docker_runner import run_in_docker, is_docker_available
from tools.github_pusher import push_to_github, extract_files_from_crew_output


OUTPUT_DIR = Path("outputs")


class DevSquadCrew:
    """
    Orchestrates the four-agent DevSquad pipeline.

    Parameters
    ----------
    task_description : plain-English description of what to build
    use_docker       : if True, run QA tests inside a Docker container
    push_to_github   : if True, push extracted files to a new GitHub repo
    """

    def __init__(
        self,
        task_description: str,
        use_docker: bool = False,
        push_to_github: bool = False,
    ) -> None:
        self.task_description = task_description
        self.use_docker = use_docker
        self._push_to_github = push_to_github

        self.pm = build_project_manager()
        self.dev = build_developer()
        self.reviewer = build_code_reviewer()
        self.qa = build_qa_tester()

        (
            self.spec_task,
            self.dev_task,
            self.review_task,
            self.qa_task,
        ) = build_tasks(
            pm=self.pm,
            dev=self.dev,
            reviewer=self.reviewer,
            qa=self.qa,
            task_description=task_description,
        )

        # CrewAI 1.x: max_rpm is no longer a Crew parameter
        self.crew = Crew(
            agents=[self.pm, self.dev, self.reviewer, self.qa],
            tasks=[self.spec_task, self.dev_task, self.review_task, self.qa_task],
            process=Process.sequential,
            verbose=True,
            memory=False,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=10, max=60),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _kickoff_with_retry(self) -> str:
        """Call crew.kickoff() with automatic retry on transient errors."""
        result = self.crew.kickoff()
        # CrewAI 1.x returns CrewOutput; .raw gives the final string
        if hasattr(result, "raw"):
            return result.raw
        return str(result)

    def run(self) -> str:
        """Execute the full DevSquad pipeline and return the final output."""
        print("[DevSquad] Starting crew kickoff...")
        start = time.time()

        raw_output = self._kickoff_with_retry()

        elapsed = time.time() - start
        print(f"[DevSquad] Crew finished in {elapsed:.1f}s")

        self._save_output(raw_output)

        if self.use_docker:
            self._run_docker_qa(raw_output)

        if self._push_to_github:
            self._push_files(raw_output)

        return raw_output

    def _save_output(self, raw_output: str) -> None:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        raw_path = OUTPUT_DIR / f"devsquad_output_{timestamp}.txt"
        raw_path.write_text(raw_output, encoding="utf-8")
        print(f"[DevSquad] Raw output saved → {raw_path}")

        files = extract_files_from_crew_output(raw_output)
        if files:
            files_dir = OUTPUT_DIR / f"files_{timestamp}"
            files_dir.mkdir(exist_ok=True)
            for filename, content in files.items():
                (files_dir / filename).write_text(content, encoding="utf-8")
            print(f"[DevSquad] {len(files)} source files extracted → {files_dir}/")

    def _run_docker_qa(self, raw_output: str) -> None:
        if not is_docker_available():
            print("[DevSquad][Docker] Docker daemon not found — skipping.")
            return

        files = extract_files_from_crew_output(raw_output)
        test_code = files.get("test_suite.py", "")
        requirements = files.get("requirements.txt", "")

        if not test_code:
            print("[DevSquad][Docker] test_suite.py not found — skipping.")
            return

        print("[DevSquad][Docker] Running test_suite.py in isolated container...")
        result = run_in_docker(
            code=test_code,
            requirements=f"pytest==7.4.4\npytest-mock==3.12.0\nresponses==0.25.0\n{requirements}",
            timeout_seconds=120,
        )
        print(f"[DevSquad][Docker] Exit code: {result['returncode']}")
        if result["stdout"]:
            print("[DevSquad][Docker] STDOUT:\n" + result["stdout"])
        if result["stderr"]:
            print("[DevSquad][Docker] STDERR:\n" + result["stderr"])

    def _push_files(self, raw_output: str) -> None:
        files = extract_files_from_crew_output(raw_output)
        if not files:
            print("[DevSquad][GitHub] No files extracted — skipping push.")
            return

        files["README.md"] = (
            "# DevSquad Output\n\n"
            "Generated by DevSquad — 4-agent autonomous engineering team.\n\n"
            f"**Task:** {self.task_description}\n"
        )

        print(f"[DevSquad][GitHub] Pushing {len(files)} files...")
        result = push_to_github(
            files=files,
            repo_name="devsquad-output",
            description=f"DevSquad output: {self.task_description[:80]}",
        )
        print(f"[DevSquad][GitHub] {result['message']}")
