"""
Retrieval hit rate for keyword, semantic and hybrid search.

    python eval/run_eval.py --list    show the indexed patents and their IDs
    python eval/run_eval.py           score the queries in eval/queries.json

A query is a hit when at least one of its expected patents is in the top
results. Fill in expected_patent_ids yourself, by reading the patents and not
by copying what a search returns, or the score only measures that search.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opensearch_client import get_opensearch_client  # noqa: E402
from patent_search_tools import search_patents  # noqa: E402
from review import patent_key  # noqa: E402

MODES = ("keyword", "semantic", "hybrid")
QUERIES = Path(__file__).with_name("queries.json")


def evaluate(queries, search=search_patents, top_k=5):
    """
    Returns:
        dict: mode -> (hits, queries scored). Queries without expected IDs are left out.
    """
    scored = [q for q in queries if q["expected_patent_ids"]]
    scores = {}
    for mode in MODES:
        hits = 0
        for query in scored:
            results, warning = search(mode, query["query"], top_k)
            if warning:
                raise RuntimeError(warning)
            found = {patent_key(r["_source"]["patent_id"]) for r in results}
            hits += bool(found & {patent_key(i) for i in query["expected_patent_ids"]})
        scores[mode] = (hits, len(scored))
    return scores


def list_patents():
    client = get_opensearch_client("localhost", 9200)
    response = client.search(index="patents", body={"size": 1000, "_source": ["patent_id", "title"]})
    for hit in sorted(response["hits"]["hits"], key=lambda h: h["_source"]["patent_id"]):
        print(f"{patent_key(hit['_source']['patent_id'])}  {hit['_source'].get('title')}")


def main(argv=None, search=search_patents):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("queries", nargs="?", default=QUERIES, help="queries file")
    parser.add_argument("--top-k", type=int, default=5, help="results counted per query")
    parser.add_argument("--list", action="store_true", help="show indexed patents and stop")
    options = parser.parse_args(argv)
    if options.list:
        list_patents()
        return 0

    queries = json.loads(Path(options.queries).read_text(encoding="utf-8"))["queries"]
    skipped = sum(not q["expected_patent_ids"] for q in queries)
    if skipped == len(queries):
        print(f"Nothing to score: fill in expected_patent_ids in {options.queries}.")
        return 1

    scores = evaluate(queries, search, options.top_k)
    print(f"Hit rate in the top {options.top_k} results:")
    for mode, (hits, total) in scores.items():
        print(f"  {mode:<9} {hits}/{total}  {hits / total:.0%}")
    if skipped:
        print(f"{skipped} {'query' if skipped == 1 else 'queries'} skipped: no expected IDs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
