from types import SimpleNamespace
from datetime import date
import os

# Keep CrewAI from sending telemetry while tests run.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import litellm
import pytest

import patent_crew


def make_crew(model_name):
    llm = patent_crew.create_llm(model_name)
    agents = patent_crew.build_agents(llm, "Lithium Battery")
    check = patent_crew.ForecastCheck(lambda: ((), ""))
    analysis = patent_crew.create_analysis_crew(agents, "Lithium Battery", "", "", check)
    planning = patent_crew.create_planning_crew(agents, "Lithium Battery")
    return SimpleNamespace(agents=list(agents.values()), tasks=planning.tasks + analysis.tasks)


@pytest.fixture(autouse=True)
def ignore_local_settings(monkeypatch):
    """Keep a developer's own .env and shell settings out of these tests."""
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.setattr(patent_crew, "load_dotenv", lambda: None, raising=False)


@pytest.mark.parametrize(
    "selected", ["llama3.2:3b", "ollama/llama3.2:3b", "ollama_chat/llama3.2:3b"]
)
def test_agents_use_the_ollama_chat_provider(monkeypatch, selected):
    # The "ollama/" provider crashes in litellm 1.68.0 when the last message
    # is from the assistant, which happens whenever CrewAI retries a reply.
    monkeypatch.setattr(patent_crew, "check_ollama_availability", lambda: ["llama3.2:3b"])
    monkeypatch.setattr(patent_crew, "test_model", lambda name: True)

    crew = make_crew(selected)

    assert {agent.llm.model for agent in crew.agents} == {"ollama_chat/llama3.2:3b"}


def sent_messages(monkeypatch, messages):
    """Send messages through the crew's model and return what reaches litellm."""
    monkeypatch.setattr(patent_crew, "check_ollama_availability", lambda: ["llama3.2:3b"])
    monkeypatch.setattr(patent_crew, "test_model", lambda name: True)
    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}}]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    crew = make_crew("llama3.2:3b")
    crew.agents[0].llm.call(messages)
    return seen["messages"]


def test_model_is_given_a_turn_when_the_conversation_ends_with_the_assistant(monkeypatch):
    # Sent as is, the model treats its turn as finished and replies with nothing.
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "that reply could not be parsed"},
    ]

    sent = sent_messages(monkeypatch, messages)

    assert sent[:2] == messages
    assert sent[-1]["role"] == "user"
    assert len(messages) == 2  # CrewAI's own history is left alone


def test_conversation_ending_with_the_user_is_sent_unchanged(monkeypatch):
    messages = [{"role": "user", "content": "task"}]

    assert sent_messages(monkeypatch, messages) == messages


def test_agent_model_setting_picks_a_hosted_model_without_ollama(monkeypatch):
    def no_ollama(*args):
        raise AssertionError("Ollama should not be checked for a hosted model")

    monkeypatch.setenv("AGENT_MODEL", "gemini/some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(patent_crew, "check_ollama_availability", no_ollama)
    monkeypatch.setattr(patent_crew, "test_model", no_ollama)

    crew = make_crew("llama3.2:3b")

    assert {agent.llm.model for agent in crew.agents} == {"gemini/some-model"}


def test_hosted_model_calls_are_retried(monkeypatch):
    # Hosted models answer 503 or 429 when busy; one such reply ended a whole run.
    monkeypatch.setenv("AGENT_MODEL", "gemini/some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    seen = {}

    def fake_completion(**params):
        seen.update(params)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "ok"}}]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    crew = make_crew("llama3.2:3b")
    crew.agents[0].llm.call([{"role": "user", "content": "task"}])

    assert seen["num_retries"] >= 3


@pytest.fixture
def crew(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "gemini/some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    return make_crew("llama3.2:3b")


def test_each_agent_gets_only_the_tools_its_job_needs(crew):
    tools = {agent.role: {tool.name.split()[-1] for tool in agent.tools} for agent in crew.agents}
    search = {"search_patents_keyword", "search_patents_semantic", "search_patents_hybrid"}

    assert tools == {
        "Research Director": {"analyze_patent_trends"},
        "Patent Retriever": search | {"fetch_more_patents"},
        "Patent Data Analyst": {"analyze_patent_trends", "search_patents_hybrid"},
        "Innovation Forecaster": set(),
    }


def test_every_task_states_todays_date(crew):
    # Without it the model guessed which "last 3 years" were meant.
    for task in crew.tasks:
        assert date.today().isoformat() in task.description
