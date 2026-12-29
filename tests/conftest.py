import os
import sys

import pytest

# Keep CrewAI from sending telemetry while tests run.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def default_fetch_limit(monkeypatch):
    """A developer's own SERPAPI_MAX_CALLS must not change what the tests see."""
    monkeypatch.delenv("SERPAPI_MAX_CALLS", raising=False)


def hit(patent_id, score=1.0):
    return {
        "_id": patent_id,
        "_score": score,
        "_source": {
            "patent_id": patent_id,
            "title": f"Title {patent_id}",
            "publication_date": "2024-01-01",
            "abstract": f"Abstract {patent_id}",
        },
    }


class FakeOpenSearch:
    """Stands in for the server: fixed hits for the keyword and vector queries."""

    def __init__(self):
        self.keyword_hits = []
        self.vector_hits = []
        self.bodies = []
        self.error = None

    def search(self, index, body):
        self.bodies.append(body)
        if self.error:
            raise self.error
        hits = self.vector_hits if "knn" in str(body["query"]) else self.keyword_hits
        return {"hits": {"hits": hits[: body["size"]]}}


@pytest.fixture
def opensearch(monkeypatch):
    import patent_search_tools

    fake = FakeOpenSearch()
    monkeypatch.setattr(patent_search_tools, "get_opensearch_client", lambda host, port: fake)
    monkeypatch.setattr(patent_search_tools, "get_embedding", lambda text: [0.1, 0.2])
    return fake


@pytest.fixture
def embedding_down(monkeypatch, opensearch):
    import patent_search_tools

    def fail(text):
        raise Exception("Error fetching embedding: 404, model not found")

    monkeypatch.setattr(patent_search_tools, "get_embedding", fail)
