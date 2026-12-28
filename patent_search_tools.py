from embeddings import get_embedding
from opensearch_client import get_opensearch_client

def keyword_search(query_text, top_k=20):
    if not query_text:
        print("Keyword search error: query_text is empty.")
        return []
    client = get_opensearch_client("localhost", 9200)
    index_name = "patents"

    try:
        search_query = {
            "size": top_k,
            "query": {"match": {"abstract": query_text}},
            "_source": ["title", "abstract", "publication_date", "patent_id"],
        }

        response = client.search(index=index_name, body=search_query)
        return response["hits"]["hits"] or []
    except Exception as e:
        print(f"Keyword search error: {e}")
        return []

def semantic_search(query_text, top_k=20):
    if not query_text:
        print("Semantic search error: query_text is empty.")
        return []
    client = get_opensearch_client("localhost", 9200)
    index_name = "patents"

    try:
        query_embedding = get_embedding(query_text)

        search_query = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_embedding,
                        "k": top_k,
                    }
                }
            },
            "_source": ["title", "abstract", "publication_date", "patent_id"],
        }

        response = client.search(index=index_name, body=search_query)
        return response["hits"]["hits"] or []
    except Exception as e:
        print(f"Semantic search error: {e}")
        return []

# Reciprocal rank fusion constant: larger values flatten the gap between ranks.
RRF_K = 60


def search_patents(mode, query_text, top_k=20, start_date=None, end_date=None):
    """
    Search the patent index.

    Args:
        mode: "keyword", "semantic" or "hybrid". Hybrid runs both searches and
            merges the two result lists by rank: keyword (BM25) scores have no
            upper limit while vector scores stay small, so adding them would let
            keywords dominate.
        start_date, end_date: optional publication date limits.

    Returns:
        tuple: (hits, warning). warning is None unless a hybrid search had to
        fall back to keyword results.

    Raises:
        Exception: if the search, or the embedding a semantic search needs, fails.
    """
    client = get_opensearch_client("localhost", 9200)

    limits = {}
    if start_date:
        limits["gte"] = start_date
    if end_date:
        limits["lte"] = end_date
    filters = [{"range": {"publication_date": limits}}] if limits else []

    # Hybrid lists are deeper than top_k so that agreement between them can surface.
    # The date filter is applied after the nearest-neighbour step, so go deeper still.
    depth = top_k * (10 if filters else 3)

    def run(query, size):
        if filters:
            query = {"bool": {"must": [query], "filter": filters}}
        body = {
            "size": size,
            "query": query,
            "_source": ["title", "abstract", "publication_date", "patent_id"],
        }
        return client.search(index="patents", body=body)["hits"]["hits"]

    def keyword(size):
        return run({"match": {"abstract": query_text}}, size)

    def semantic(size):
        vector = get_embedding(query_text)
        return run({"knn": {"embedding": {"vector": vector, "k": depth}}}, size)

    if mode == "keyword":
        return keyword(top_k), None
    if mode == "semantic":
        return semantic(top_k), None

    ranked_lists = [keyword(depth)]
    warning = None
    try:
        ranked_lists.append(semantic(depth))
    except Exception as e:
        warning = f"Semantic search unavailable, keyword results only ({e})"

    scores, hits = {}, {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            scores[hit["_id"]] = scores.get(hit["_id"], 0) + 1 / (RRF_K + rank)
            hits.setdefault(hit["_id"], hit)

    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [{**hits[i], "_score": round(scores[i], 4)} for i in best], warning


def hybrid_search(query_text, top_k=20):
    if not query_text:
        print("Hybrid search error: query_text is empty.")
        return []

    try:
        hits, warning = search_patents("hybrid", query_text, top_k)
    except Exception as e:
        print(f"Hybrid search error: {e}")
        return []

    if warning:
        print(warning)
    return hits

def title_expansion_search(query_text, refinement_steps=3, top_k=20):
    """Keyword search repeated, adding the top result's title to the query."""
    if not query_text:
        print("Title expansion search error: query_text is empty.")
        return []
    client = get_opensearch_client("localhost", 9200)
    index_name = "patents"

    all_results = []
    current_query = query_text

    for i in range(refinement_steps):
        try:
            search_query = {
                "size": top_k,
                "query": {"match": {"abstract": current_query}},
                "_source": ["title", "abstract", "publication_date", "patent_id"],
            }

            response = client.search(index=index_name, body=search_query)
            results = response["hits"]["hits"] or []

            for result in results:
                if result not in all_results:
                    all_results.append(result)

            if not results:
                break

            # Refine query based on top result
            top_result = results[0]
            current_query += f" {top_result['_source'].get('title', '')}"

        except Exception as e:
            print(f"Title expansion search error at step {i}: {e}")
            break

    return all_results or []