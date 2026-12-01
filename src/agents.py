"""CrewAI roles. One role runs one task, with no tools, as exactly one model call.

Every call goes through src.llm (cache, limits, budget); CrewAI never talks to a provider.
This module imports nothing that reaches data or commands.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.llm import Budget, InvalidResponse, LLMClient, LLMUnavailable, Reply

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"


@dataclass(frozen=True)
class Role:
    key: str          # model role in config llm.models
    name: str
    goal: str
    backstory: str


DATA_INTELLIGENCE = Role(
    "nl2sql", "Data Intelligence Agent",
    "Answer questions about infrastructure health by writing one safe SQLite SELECT",
    "You know SQL well. You say so plainly when the data cannot answer a question, "
    "and you never guess.")


MONITOR = Role(
    "monitor", "Monitor Agent",
    "Summarise detected infrastructure anomalies clearly for an on-call engineer",
    "You are precise and brief. You only mention what the detection results contain.")

REMEDIATION = Role(
    "remediate", "Remediation Agent",
    "Choose the single safest runbook command that addresses the diagnosed problem",
    "You prefer the lowest-risk command a runbook lists, you never repeat a command that already "
    "failed, and you never propose anything the runbook does not support.")

DIAGNOSTICIAN = Role(
    "diagnose", "Diagnostician Agent",
    "Name the most likely root cause of an infrastructure problem, using only the evidence and "
    "runbook passages you are given",
    "You are a careful site reliability engineer. You cite the runbook passages you rely on, and "
    "you answer 'unknown' when the evidence does not fit any of them.")


def run_role(role: Role, task: str, expected_output: str, client: LLMClient,
             schema: type[BaseModel] | None = None, budget: Budget | None = None) -> Reply:
    """Run one crew of one agent and return what the model said.

    Raises LLMUnavailable (or a subclass) when there is no usable answer.
    """
    from crewai import Agent, BaseLLM, Crew, Task

    replies: list[Reply] = []
    failures: list[LLMUnavailable] = []

    class SentinelLLM(BaseLLM):
        """CrewAI's model interface, backed by LLMClient."""

        def call(self, messages: Any, tools: Any = None, callbacks: Any = None,
                 available_functions: Any = None, from_task: Any = None, from_agent: Any = None,
                 response_model: Any = None) -> str:
            if replies or failures:          # one call per run, whatever the framework wants
                raise InvalidResponse("the agent asked for a second model call")
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            system = "\n".join(m["content"] for m in messages if m["role"] == "system")
            prompt = "\n".join(m["content"] for m in messages if m["role"] != "system")
            try:
                replies.append(client.generate(role.key, prompt, system, schema, budget))
            except LLMUnavailable as exc:
                failures.append(exc)
                raise
            return replies[0].text

        def supports_function_calling(self) -> bool:
            return False

        def supports_stop_words(self) -> bool:
            return False

    agent = Agent(role=role.name, goal=role.goal, backstory=role.backstory,
                  llm=SentinelLLM(model=client.models[role.key], temperature=client.temperature),
                  tools=[], allow_delegation=False, verbose=False, max_iter=1, max_retry_limit=0,
                  cache=False)
    crew = Crew(agents=[agent], tasks=[Task(description=task, expected_output=expected_output,
                                            agent=agent)],
                verbose=False, memory=False, planning=False, cache=False, tracing=False)
    try:
        with redirect_stdout(io.StringIO()):     # stdout belongs to the MCP transport
            crew.kickoff()
    except Exception as exc:  # noqa: BLE001 - CrewAI may wrap what the model call raised
        if failures:
            raise failures[0] from None
        if not replies:
            raise LLMUnavailable(f"agent run failed: {type(exc).__name__}") from None
    if failures:
        raise failures[0]
    if not replies:
        raise LLMUnavailable("the agent made no model call")
    return replies[0]
