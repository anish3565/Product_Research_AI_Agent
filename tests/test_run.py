"""The whole run, with the real CrewAI flow and a scripted model."""
import json

import litellm
import pytest
from conftest import hit

import patent_crew

ABSTRACT = "The anode keeps 80% capacity after 500 cycles."
ID = "patent/CN111111111B/en"


def forecast(reasoning):
    return "Thought: done\nFinal Answer: " + json.dumps({"forecasts": [{
        "technology": "Silicon anodes", "reasoning": reasoning,
        "evidence": [ID], "confidence": "medium"}]})


class Model:
    def __init__(self, forecasts):
        self.forecasts = list(forecasts)
        self.prompts = []

    def __call__(self, **params):
        prompt = "\n".join(str(m["content"]) for m in params["messages"])
        self.prompts.append(prompt)
        if "Which results are really about" in prompt:
            text = json.dumps({"relevant": [ID], "new_query": ""})
        elif "You are Research Director" in prompt:
            text = 'Thought: done\nFinal Answer: {"sub_technologies": ["anode"]}'
        elif "You are Innovation Forecaster" in prompt:
            text = forecast(self.forecasts.pop(0))
        else:
            text = "<think>secret reasoning</think>Thought: done\nFinal Answer: summary"
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": text}}])


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_MODEL", "gemini/some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    monkeypatch.setattr(patent_crew, "load_dotenv", lambda: None)
    found = hit(ID)
    found["_source"].update(patent_id=ID, abstract=ABSTRACT)
    monkeypatch.setattr(patent_crew, "search_patents", lambda *a, **k: ([found], None))
    monkeypatch.setattr(patent_crew, "trend_report", lambda topics=(): "Counts from 1 patents.")

    def start(forecasts, model_class=Model):
        model = model_class(forecasts)
        monkeypatch.setattr(litellm, "completion", model)
        report = patent_crew.run_patent_analysis("Lithium Battery", save_dir=tmp_path)
        trace_file = next(tmp_path.glob("*_trace.json"))
        return report, json.loads(trace_file.read_text(encoding="utf-8")), model, tmp_path

    return start


def test_supported_forecast_is_reported_and_saved_with_its_trace(run):
    report, trace, model, folder = run(["Capacity of 80% after 500 cycles."])

    assert "1. **Silicon anodes**" in report and "NOT FULLY VERIFIED" not in report
    assert next(folder.glob("*.md")).read_text(encoding="utf-8") == report
    assert trace["sub_technologies"] == ["anode"]
    assert trace["searches"][0]["query"] == "anode"
    assert trace["verified"] is True


def test_unsupported_figure_is_sent_back_and_the_revision_is_used(run):
    report, trace, model, folder = run(["Up 45%.", "Capacity of 80%."])

    assert "45%" not in report and "Capacity of 80%." in report
    assert [bool(r["problems"]) for r in trace["checks"]] == [True, False]
    assert any("Fix these problems" in p and "45%" in p for p in model.prompts)


def test_after_two_revisions_the_report_says_it_is_not_verified(run):
    report, trace, model, folder = run(["Up 45%.", "Up 46%.", "Up 47%."])

    assert "NOT FULLY VERIFIED" in report and "47%" in report
    assert len(trace["checks"]) == 3 and trace["verified"] is False


def test_thinking_never_reaches_later_agents(run):
    report, trace, model, folder = run(["Capacity of 80%."])

    assert not any("secret reasoning" in p for p in model.prompts)


def test_without_evidence_nothing_is_forecast(run, monkeypatch):
    monkeypatch.setattr(patent_crew, "search_patents", lambda *a, **k: ([], None))

    report, trace, model, folder = run([])

    assert "No relevant patents" in report and trace["checks"] == []


def test_a_weak_topic_is_filled_by_fetching_and_the_report_says_so(run, monkeypatch):
    indexed = []

    def search(*args, **kwargs):
        return list(indexed), None

    def fetch(query, max_calls):
        found = hit(ID)
        found["_source"].update(patent_id=ID, abstract=ABSTRACT)
        indexed.append(found)
        return [ID], 2, None

    class Fetching(Model):
        def __call__(self, **params):
            prompt = "\n".join(str(m["content"]) for m in params["messages"])
            if "Which results are really about" in prompt and not indexed:
                text = json.dumps({"relevant": [], "action": "fetch", "new_query": ""})
                return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": text}}])
            return super().__call__(**params)

    monkeypatch.setenv("SERP_API_KEY", "not-a-real-key")
    monkeypatch.setattr(patent_crew, "search_patents", search)
    monkeypatch.setattr(patent_crew, "fetch_patents", fetch)

    report, trace, model, folder = run(["Capacity of 80%."], model_class=Fetching)

    assert trace["fetched"] == [ID]
    assert "downloaded during this run: " + ID in report
