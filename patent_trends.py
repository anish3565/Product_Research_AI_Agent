"""Patent trend counts, computed by OpenSearch so the model only explains them."""
from opensearch_client import get_opensearch_client

YEARS = {
    "date_histogram": {
        "field": "publication_date",
        "calendar_interval": "year",
        "format": "yyyy",
    }
}


def year_counts(aggregation):
    return [(b["key_as_string"], b["doc_count"]) for b in aggregation["buckets"]]


def describe_years(years):
    """'2024: 3, 2025: 5' followed by the change between the last two years."""
    text = ", ".join(f"{year}: {count}" for year, count in years)
    change = ""
    if len(years) > 1:
        (previous, before), (last, after) = years[-2:]
        change = f"{previous} to {last}: {after - before:+d}"
    return text, change


def trend_report(topics=()):
    """
    Count patents per year, per company, per CPC code and per sub-topic.

    Args:
        topics: sub-topic phrases. A patent counts for a topic when its abstract
            contains all the words of the phrase.

    Returns:
        str: the counts as text.
    """
    aggregations = {
        "years": YEARS,
        "assignees": {"terms": {"field": "assignees", "size": 10}},
        "cpc_codes": {"terms": {"field": "cpc_codes", "size": 10}},
    }
    if topics:
        filters = {
            topic: {"match": {"abstract": {"query": topic, "operator": "and"}}}
            for topic in topics
        }
        aggregations["topics"] = {"filters": {"filters": filters}, "aggs": {"years": YEARS}}

    client = get_opensearch_client("localhost", 9200)
    response = client.search(
        index="patents",
        body={"size": 0, "track_total_hits": True, "aggs": aggregations},
    )
    found = response["aggregations"]

    lines = [
        f"Counts from {response['hits']['total']['value']} patents. They cover "
        "only the patents in this index, and the latest year may be incomplete."
    ]
    overall = year_counts(found["years"])
    years, change = describe_years(overall)
    lines.append(f"Patents per publication year: {years}")
    if change:
        lines.append(f"Change {change}")
    for title, name in (("Top assignees", "assignees"), ("Top CPC codes", "cpc_codes")):
        lines.append(f"{title}:")
        lines += [f"  {b['key']}: {b['doc_count']}" for b in found[name]["buckets"]]
    if topics:
        lines.append("Sub-topics:")
        for topic, bucket in found["topics"]["buckets"].items():
            # A topic's histogram stops at its own last match; show every year.
            matched = dict(year_counts(bucket["years"]))
            years, change = describe_years([(y, matched.get(y, 0)) for y, _ in overall])
            line = f"  {topic}: {bucket['doc_count']} patents ({years})"
            lines.append(f"{line}; {change}" if change else line)
    return "\n".join(lines)
