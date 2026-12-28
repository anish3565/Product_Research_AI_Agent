from conftest import hit

from patent_crew import SearchPatentsByDateRangeTool, SearchPatentsTool
from patent_search_tools import hybrid_search


def ids(hits):
    return [h["_source"]["patent_id"] for h in hits]


def test_agent_search_returns_patent_only_vector_search_finds(opensearch):
    opensearch.keyword_hits = [hit("KW1")]
    opensearch.vector_hits = [hit("VEC1")]

    output = SearchPatentsTool()._run(query="solid electrolyte")

    assert "KW1" in output
    assert "VEC1" in output


def test_agent_date_search_returns_patent_only_vector_search_finds(opensearch):
    opensearch.vector_hits = [hit("VEC1")]

    output = SearchPatentsByDateRangeTool()._run(
        query="anode", start_date="2024-01-01", end_date="2024-12-31"
    )

    assert "VEC1" in output


def test_date_range_limits_both_keyword_and_vector_search(opensearch):
    SearchPatentsByDateRangeTool()._run(
        query="anode", start_date="2024-01-01", end_date="2024-12-31"
    )

    wanted = {"range": {"publication_date": {"gte": "2024-01-01", "lte": "2024-12-31"}}}
    assert len(opensearch.bodies) == 2
    for body in opensearch.bodies:
        assert body["query"]["bool"]["filter"] == [wanted]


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

    output = SearchPatentsTool()._run(query="anode")

    assert "KW1" in output
    assert "keyword results only" in output
    assert "model not found" in output


def test_agent_gets_an_error_not_an_empty_result_when_opensearch_fails(opensearch):
    opensearch.error = ConnectionError("Failed to connect to OpenSearch")

    output = SearchPatentsTool()._run(query="anode")

    assert output.startswith("Error searching patents:")


def test_agent_is_told_when_nothing_matches(opensearch):
    assert SearchPatentsTool()._run(query="anode") == "No patents found."


def test_manual_search_returns_empty_list_when_opensearch_fails(opensearch):
    opensearch.error = ConnectionError("down")

    assert hybrid_search("anode") == []
