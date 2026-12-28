import pytest
from conftest import hit

from patent_crew import HybridSearchTool, KeywordSearchTool, SemanticSearchTool
from patent_search_tools import hybrid_search


def ids(hits):
    return [h["_source"]["patent_id"] for h in hits]


def test_keyword_tool_runs_only_the_keyword_query(opensearch):
    opensearch.keyword_hits = [hit("KW1")]
    opensearch.vector_hits = [hit("VEC1")]

    output = KeywordSearchTool()._run(query="anode")

    assert "KW1" in output and "VEC1" not in output


def test_semantic_tool_runs_only_the_vector_query(opensearch):
    opensearch.keyword_hits = [hit("KW1")]
    opensearch.vector_hits = [hit("VEC1")]

    output = SemanticSearchTool()._run(query="anode")

    assert "VEC1" in output and "KW1" not in output


def test_hybrid_tool_runs_both_queries(opensearch):
    opensearch.keyword_hits = [hit("KW1")]
    opensearch.vector_hits = [hit("VEC1")]

    output = HybridSearchTool()._run(query="anode")

    assert "KW1" in output and "VEC1" in output


def test_search_result_shows_id_title_date_and_short_abstract(opensearch):
    long_hit = hit("P1")
    long_hit["_source"]["abstract"] = "a" * 500
    opensearch.keyword_hits = [long_hit]

    output = KeywordSearchTool()._run(query="anode")

    for expected in ("Patent ID: P1", "Title: Title P1", "Date: 2024-01-01"):
        assert expected in output
    assert "a" * 201 not in output


@pytest.mark.parametrize("tool", [KeywordSearchTool, SemanticSearchTool, HybridSearchTool])
def test_every_search_tool_can_limit_by_date(opensearch, tool):
    tool()._run(query="anode", start_date="2024-01-01", end_date="2024-12-31")

    wanted = {"range": {"publication_date": {"gte": "2024-01-01", "lte": "2024-12-31"}}}
    assert opensearch.bodies
    for body in opensearch.bodies:
        assert body["query"]["bool"]["filter"] == [wanted]


def test_a_start_date_alone_still_limits_the_search(opensearch):
    KeywordSearchTool()._run(query="anode", start_date="2025-01-01")

    assert opensearch.bodies[0]["query"]["bool"]["filter"] == [
        {"range": {"publication_date": {"gte": "2025-01-01"}}}
    ]


def test_semantic_tool_reports_an_error_when_embedding_fails(opensearch, embedding_down):
    output = SemanticSearchTool()._run(query="anode")

    assert output.startswith("Error searching patents:")


def test_patent_found_by_both_searches_ranks_first(opensearch):
    opensearch.keyword_hits = [hit("KW1", 30.0), hit("BOTH", 20.0)]
    opensearch.vector_hits = [hit("VEC1", 0.9), hit("BOTH", 0.8)]

    assert ids(hybrid_search("anode"))[0] == "BOTH"


def test_large_keyword_scores_do_not_bury_vector_results(opensearch):
    opensearch.keyword_hits = [hit("KW1", 30.0), hit("KW2", 29.0), hit("KW3", 28.0)]
    opensearch.vector_hits = [hit("VEC1", 0.9)]

    assert "VEC1" in ids(hybrid_search("anode", top_k=2))


def test_returns_at_most_top_k_without_duplicates(opensearch):
    opensearch.keyword_hits = [hit("A"), hit("B"), hit("C")]
    opensearch.vector_hits = [hit("B"), hit("C"), hit("D")]

    found = ids(hybrid_search("anode", top_k=3))

    assert len(found) == 3
    assert len(set(found)) == 3


def test_agent_is_told_when_only_keyword_search_ran(opensearch, embedding_down):
    opensearch.keyword_hits = [hit("KW1")]

    output = HybridSearchTool()._run(query="anode")

    assert "KW1" in output
    assert "keyword results only" in output
    assert "model not found" in output


def test_agent_gets_an_error_not_an_empty_result_when_opensearch_fails(opensearch):
    opensearch.error = ConnectionError("Failed to connect to OpenSearch")

    output = HybridSearchTool()._run(query="anode")

    assert output.startswith("Error searching patents:")


def test_agent_is_told_when_nothing_matches(opensearch):
    assert HybridSearchTool()._run(query="anode") == "No patents found."


def test_manual_search_returns_empty_list_when_opensearch_fails(opensearch):
    opensearch.error = ConnectionError("down")

    assert hybrid_search("anode") == []
