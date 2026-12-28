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


def search_patents_hybrid(query_text, top_k=20, start_date=None, end_date=None):
    """
    Run a keyword and a vector search and merge the two result lists by rank.

    Keyword (BM25) scores have no upper limit while vector scores stay small,
    so the lists are combined by position rather than by adding scores.

    Returns:
        tuple: (hits, warning). warning is None unless the vector search failed
        and the hits come from keyword search alone.

    Raises:
        Exception: if OpenSearch cannot be reached or the keyword search fails.
    """
    client = get_opensearch_client("localhost", 9200)

    filters = []
    if start_date and end_date:
        filters.append(
            {"range": {"publication_date": {"gte": start_date, "lte": end_date}}}
        )
    # Each list is deeper than top_k so that agreement between them can surface.
    # The date filter is applied after the nearest-neighbour step, so go deeper still.
    depth = top_k * (10 if filters else 3)

    def run(query):
        if filters:
            query = {"bool": {"must": [query], "filter": filters}}
        body = {
            "size": depth,
            "query": query,
            "_source": ["title", "abstract", "publication_date", "patent_id"],
        }
        return client.search(index="patents", body=body)["hits"]["hits"]

    ranked_lists = [run({"match": {"abstract": query_text}})]
    warning = None
    try:
        embedding = get_embedding(query_text)
        ranked_lists.append(
            run({"knn": {"embedding": {"vector": embedding, "k": depth}}})
        )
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
        hits, warning = search_patents_hybrid(query_text, top_k)
    except Exception as e:
        print(f"Hybrid search error: {e}")
        return []

    if warning:
        print(warning)
    return hits

def iterative_search(query_text, refinement_steps=3, top_k=20):
    if not query_text:
        print("Iterative search error: query_text is empty.")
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
            print(f"Iterative search error at step {i}: {e}")
            break

    return all_results or []