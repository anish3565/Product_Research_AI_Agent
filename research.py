"""Searches each sub-technology again, with a rewritten query, until it has evidence."""
import json
import logging
from dataclasses import dataclass, field

MAX_ROUNDS = 3
# Fewer relevant patents than this is weak evidence.
ENOUGH = 3
MAX_TOPICS = 4


@dataclass
class Findings:
    patents: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    weak_topics: list = field(default_factory=list)


def read_json(text):
    """The JSON object in a model's answer, or {} if there is none."""
    start, end = text.find("{"), text.rfind("}")
    try:
        found = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def sub_technologies(text, research_area):
    """The director's list of sub-technologies."""
    listed = read_json(text).get("sub_technologies")
    topics = [t.strip() for t in listed if isinstance(t, str) and t.strip()] if isinstance(listed, list) else []
    return topics[:MAX_TOPICS] or [research_area]


def judge_prompt(topic, query, hits):
    results = "\n".join(
        f"- {h['_source'].get('patent_id')}: {h['_source'].get('title')}. "
        f"{h['_source'].get('abstract', '')[:200]}"
        for h in hits
    ) or "(no results)"
    return (
        f"Sub-technology: {topic}\nSearch query used: {query}\nResults:\n{results}\n\n"
        "Which results are really about this sub-technology? If fewer than "
        f"{ENOUGH} are, write a different search query likely to find more.\n"
        'Reply with JSON only: {"relevant": ["<patent id>"], "new_query": "<query or empty>"}'
    )


def research(topics, search, ask, rounds=MAX_ROUNDS):
    """
    Args:
        topics: sub-technologies to find evidence for.
        search: query -> OpenSearch hits.
        ask: prompt -> the model's reply.
        rounds: the most searches per topic.

    Returns:
        Findings: relevant patents by ID, a log of every round and the weak topics.
    """
    found = Findings()
    for topic in topics:
        query, tried, relevant = topic, set(), set()
        for number in range(1, rounds + 1):
            entry = {"topic": topic, "round": number, "query": query}
            found.log.append(entry)
            tried.add(query.lower())
            try:
                hits = search(query)
                sources = {h["_source"]["patent_id"]: h["_source"] for h in hits}
                answer = read_json(ask(judge_prompt(topic, query, hits)))
            except Exception as error:
                entry["error"] = str(error)
                break
            listed = answer.get("relevant")
            kept = [i for i in listed if isinstance(i, str) and i in sources] if isinstance(listed, list) else []
            relevant.update(kept)
            found.patents.update({i: sources[i] for i in kept})
            entry.update(results=list(sources), relevant=kept)
            logging.info("Search %s/%s for %r: %r found %s relevant", number, rounds, topic, query, len(kept))
            print(f"Search {number}/{rounds} for '{topic}': '{query}' -> {len(kept)} relevant")
            query = str(answer.get("new_query") or "").strip()
            if len(relevant) >= ENOUGH or not query or query.lower() in tried:
                break
        if len(relevant) < ENOUGH:
            found.weak_topics.append(topic)
    return found
