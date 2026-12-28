import json
from datetime import date

import pytest
import requests

import ingestion
import patent_fetcher
from patent_crew import FetchPatentsTool

KEY = "secret-test-key"


class Response:
    def __init__(self, data, status_code=200):
        self.data, self.status_code = data, status_code

    def json(self):
        return self.data


class FakeSerpApi:
    def __init__(self, ids):
        self.ids = ids
        self.calls = []
        self.params = []
        self.status = 200
        self.error = None

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        self.params.append(params)
        if self.error:
            raise self.error
        if url.endswith("/search"):
            return Response({"organic_results": [
                {"patent_id": i, "serpapi_link": f"https://serpapi.test/{i}"} for i in self.ids
            ]}, self.status)
        patent_id = url.rsplit("/", 1)[1]
        return Response({
            "title": f"Title {patent_id}",
            "abstract": f"Abstract {patent_id}",
            "publication_date": "2025-05-05",
            "search_parameters": {"patent_id": patent_id},
        })


class FakeIndex:
    def __init__(self, existing=()):
        self.documents = {i: {} for i in existing}

    def search(self, index, body):
        wanted = body["query"]["term"]["patent_id"]
        return {"hits": {"total": {"value": int(wanted in self.documents)}}}

    def index(self, index, body, id=None, refresh=None):
        self.documents[id] = body


@pytest.fixture
def world(monkeypatch, tmp_path):
    api = FakeSerpApi(["P1", "P2", "P3", "P4"])
    index = FakeIndex(existing=["P1"])
    monkeypatch.setenv("SERP_API_KEY", KEY)
    monkeypatch.setattr(patent_fetcher.requests, "get", api.get)
    monkeypatch.setattr(patent_fetcher, "get_opensearch_client", lambda host, port: index)
    monkeypatch.setattr(patent_fetcher, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(ingestion, "get_embedding", lambda text: [0.1])
    return api, index, tmp_path


def test_new_patents_are_indexed_and_saved(world):
    api, index, folder = world

    output = FetchPatentsTool(calls_left=3)._run(query="anode")

    assert set(index.documents) == {"P1", "P2", "P3"}
    assert "P2" in output and "P3" in output
    assert len(list(folder.glob("*.json"))) == 2


def test_patents_already_indexed_cost_no_call(world):
    api, index, folder = world

    FetchPatentsTool(calls_left=3)._run(query="anode")

    assert not any(url.endswith("/P1") for url in api.calls)


def test_call_limit_holds_across_repeated_use_in_a_run(world):
    api, index, folder = world
    tool = FetchPatentsTool(calls_left=3)

    tool._run(query="anode")
    second = tool._run(query="cathode")

    assert len(api.calls) == 3
    assert "limit" in second


def test_missing_key_is_explained_without_calling(world, monkeypatch):
    api, index, folder = world
    monkeypatch.delenv("SERP_API_KEY")

    output = FetchPatentsTool(calls_left=3)._run(query="anode")

    assert "SERP_API_KEY" in output
    assert api.calls == []


@pytest.mark.parametrize("failure", ["status", "exception"])
def test_errors_never_show_the_key(world, failure):
    api, index, folder = world
    if failure == "status":
        api.status = 401
    else:
        api.error = requests.ConnectionError(f"https://serpapi.com/search?api_key={KEY}")

    output = FetchPatentsTool(calls_left=3)._run(query="anode")

    assert output.startswith("Error fetching patents:")
    assert KEY not in output


def test_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("SERPAPI_MAX_CALLS", "4")

    assert FetchPatentsTool().calls_left == 4


def test_one_fetch_leaves_part_of_the_run_limit_for_other_topics(world):
    api, index, folder = world
    tool = FetchPatentsTool(calls_left=6)

    added, error = tool.fetch("anode")

    assert added == ["P2", "P3"] and error is None
    assert len(api.calls) == 3 and tool.calls_left == 3
    assert tool.available()


@pytest.mark.parametrize("calls_left, key", [(1, True), (6, False)])
def test_fetching_is_unavailable_without_calls_or_a_key(world, monkeypatch, calls_left, key):
    if not key:
        monkeypatch.delenv("SERP_API_KEY")

    assert not FetchPatentsTool(calls_left=calls_left).available()


def test_search_is_limited_to_patents_published_in_the_last_three_years(world):
    api, index, folder = world

    FetchPatentsTool(calls_left=3)._run(query="anode")

    kind, day = api.params[0]["after"].split(":")
    age = (date.today() - date(int(day[:4]), int(day[4:6]), int(day[6:]))).days
    assert kind == "publication"
    assert 3 * 365 <= age <= 3 * 366
