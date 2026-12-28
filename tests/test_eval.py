import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import run_eval  # noqa: E402


def found(*ids):
    return [{"_source": {"patent_id": f"patent/{i}/en"}} for i in ids]


def fake_search(results):
    """results: {mode: {query: [ids]}}"""
    def search(mode, query, top_k):
        return found(*results[mode].get(query, [])[:top_k]), None
    return search


QUERIES = [
    {"query": "anode", "expected_patent_ids": ["CN111111111B"]},
    {"query": "cathode", "expected_patent_ids": ["patent/US2222222B2/en"]},
    {"query": "not filled in", "expected_patent_ids": []},
]


def test_hit_rate_counts_queries_with_an_expected_patent_in_the_top_results():
    search = fake_search({
        "keyword": {"anode": ["CN111111111B"]},
        "semantic": {"anode": ["CN111111111B"], "cathode": ["US2222222B2"]},
        "hybrid": {},
    })

    scores = run_eval.evaluate(QUERIES, search, top_k=5)

    assert scores == {"keyword": (1, 2), "semantic": (2, 2), "hybrid": (0, 2)}


def test_only_the_top_results_count():
    search = fake_search({m: {"anode": ["US9999999B2", "CN111111111B"]} for m in run_eval.MODES})

    assert run_eval.evaluate(QUERIES[:1], search, top_k=1)["keyword"] == (0, 1)


def test_a_hybrid_search_that_lost_its_semantic_half_is_not_scored():
    def search(mode, query, top_k):
        return [], "Semantic search unavailable" if mode == "hybrid" else None

    with pytest.raises(RuntimeError, match="Semantic search unavailable"):
        run_eval.evaluate(QUERIES, search)


def test_no_score_is_printed_while_expected_ids_are_empty(tmp_path, capsys):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps({"queries": QUERIES[2:]}), encoding="utf-8")

    assert run_eval.main([str(path)], search=None) == 1
    assert "expected_patent_ids" in capsys.readouterr().out


def test_scores_and_skipped_queries_are_printed(tmp_path, capsys):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps({"queries": QUERIES}), encoding="utf-8")
    search = fake_search({m: {"anode": ["CN111111111B"]} for m in run_eval.MODES})

    assert run_eval.main([str(path)], search=search) == 0

    out = capsys.readouterr().out
    assert "keyword" in out and "1/2" in out and "50%" in out
    assert "1 query skipped" in out


def test_shipped_queries_have_no_made_up_answers():
    path = Path(run_eval.__file__).with_name("queries.json")
    queries = json.loads(path.read_text(encoding="utf-8"))["queries"]

    assert len(queries) >= 5
    assert all(q["query"] and isinstance(q["expected_patent_ids"], list) for q in queries)
