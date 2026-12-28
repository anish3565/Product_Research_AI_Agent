"""Fetch a few more patents from SerpApi and add them to the index."""
import json
import os
import re
from datetime import date, timedelta

import requests

from ingestion import build_record
from opensearch_client import get_opensearch_client

RESULTS_DIR = "results"
SEARCH_URL = "https://serpapi.com/search"
# The research plan covers the last 3 years.
MAX_AGE_YEARS = 3


def request_json(url, key, params=None):
    """
    GET a SerpApi URL. Errors carry only the status or the error type, because
    the full request URL contains the key.
    """
    try:
        response = requests.get(url, params={**(params or {}), "api_key": key}, timeout=60)
    except requests.RequestException as error:
        raise RuntimeError(f"SerpApi request failed ({type(error).__name__})") from None
    if response.status_code != 200:
        raise RuntimeError(f"SerpApi returned HTTP {response.status_code}")
    return response.json()


def is_indexed(client, patent_id):
    body = {"size": 0, "query": {"term": {"patent_id": patent_id}}}
    return client.search(index="patents", body=body)["hits"]["total"]["value"] > 0


def fetch_patents(query, max_calls):
    """
    Search Google Patents and index the results that are not indexed yet.

    Citations are not followed. Only patents published in the last
    MAX_AGE_YEARS years are asked for.

    Args:
        query: search words.
        max_calls: the most SerpApi calls to make: one search, then one per patent.

    Returns:
        tuple: (added patent IDs, calls made, error message or None).
    """
    key = os.getenv("SERP_API_KEY")
    if not key:
        return [], 0, "SERP_API_KEY is not set, so no patents can be fetched."

    added, calls = [], 0
    since = date.today() - timedelta(days=round(MAX_AGE_YEARS * 365.25))
    try:
        client = get_opensearch_client("localhost", 9200)
        calls += 1
        found = request_json(
            SEARCH_URL, key,
            {"engine": "google_patents", "q": query, "num": 10,
             "after": f"publication:{since:%Y%m%d}"},
        ).get("organic_results", [])

        for result in found:
            if calls >= max_calls:
                break
            patent_id, link = result.get("patent_id"), result.get("serpapi_link")
            if not patent_id or not link or is_indexed(client, patent_id):
                continue
            calls += 1
            data = request_json(link, key)
            if not data.get("abstract"):
                continue
            # Kept on disk so that re-running ingestion.py does not lose it.
            os.makedirs(RESULTS_DIR, exist_ok=True)
            name = re.sub(r"\W+", "_", patent_id)
            with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            client.index(index="patents", id=patent_id, body=build_record(data), refresh=True)
            added.append(patent_id)
    except Exception as error:
        return added, calls, str(error)
    return added, calls, None
