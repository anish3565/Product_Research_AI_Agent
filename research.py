"""Searches each sub-technology until it has evidence, fetching patents if asked."""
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
    fetched: list = field(default_factory=list)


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


def judge_prompt(topic, query, hits, can_fetch, earlier=(), found_before=0):
    results = "\n".join(
        f"- {h['_source'].get('patent_id')}: {h['_source'].get('title')}. "
        f"{h['_source'].get('abstract', '')[:200]}"
        for h in hits
    ) or "(no results)"
    actions = [
        '"rewrite": search the index again with a different query likely to find more',
        '"stop": give up, the sub-technology is not worth more searching',
    ]
    if can_fetch:
        actions.insert(1, '"fetch": the index seems to lack patents on this; download '
                          'new ones for new_query, or for the same query if it is empty')
    history = ""
    if earlier:
        history = (
            f"Earlier queries for this sub-technology: {', '.join(map(repr, earlier))}\n"
            f"Relevant patents found by them: {found_before}. The index is small: if "
            "different wording keeps returning the same patents, it has no others.\n"
        )
    return (
        f"Sub-technology: {topic}\n{history}Search query used: {query}\nResults:\n{results}\n\n"
        "Which results are really about this sub-technology? If fewer than "
        f"{ENOUGH} are, choose the next action:\n- " + "\n- ".join(actions) + "\n"
        'Reply with JSON only: {"relevant": ["<patent id>"], "action": "<action>", '
        '"new_query": "<query or empty>"}'
    )


def research(topics, search, ask, rounds=MAX_ROUNDS, fetcher=None):
    """
    Args:
        topics: sub-technologies to find evidence for.
        search: query -> OpenSearch hits.
        ask: prompt -> the model's reply.
        rounds: the most searches per topic.
        fetcher: available() says whether patents can be downloaded, and
            fetch(query) returns (added patent IDs, error or None).

    Returns:
        Findings: relevant patents by ID, a log of every round, the weak topics
        and the patents downloaded.
    """
    found = Findings()
    for topic in topics:
        query, tried, relevant, earlier = topic, set(), set(), []
        rewritten = False
        for number in range(1, rounds + 1):
            entry = {"topic": topic, "round": number, "query": query}
            found.log.append(entry)
            tried.add(query.lower())
            # A download is only worth making if another search can follow.
            can_fetch = fetcher is not None and number < rounds and fetcher.available()
            try:
                hits = search(query)
                sources = {h["_source"]["patent_id"]: h["_source"] for h in hits}
                answer = read_json(ask(judge_prompt(
                    topic, query, hits, can_fetch, earlier, len(relevant))))
                earlier.append(query)
            except Exception as error:
                entry["error"] = str(error)
                break
            listed = answer.get("relevant")
            kept = [i for i in listed if isinstance(i, str) and i in sources] if isinstance(listed, list) else []
            found_nothing_new = rewritten and not set(kept) - relevant
            relevant.update(kept)
            found.patents.update({i: sources[i] for i in kept})
            entry.update(results=list(sources), relevant=kept)
            logging.info("Search %s/%s for %r: %r found %s relevant", number, rounds, topic, query, len(kept))
            print(f"Search {number}/{rounds} for '{topic}': '{query}' -> {len(kept)} relevant")
            action = answer.get("action")
            if len(relevant) >= ENOUGH or action == "stop":
                entry["action"] = "done" if len(relevant) >= ENOUGH else "stop"
                entry["chosen_by"] = None if len(relevant) >= ENOUGH else "model"
                break
            if number == rounds:
                break
            new_query = str(answer.get("new_query") or "").strip()
            # Rewording that stops finding anything means the index lacks it.
            if can_fetch and (action == "fetch" or found_nothing_new):
                entry["chosen_by"] = "model" if action == "fetch" else "rule"
                wanted = new_query or query
                added, error = fetcher.fetch(wanted)
                entry.update(action="fetch", fetched=added)
                if error:
                    entry["fetch_error"] = error
                found.fetched.extend(added)
                print(f"Fetched {len(added)} new patents for '{wanted}'")
                if added:
                    # The index changed, so the same query is worth repeating.
                    query, rewritten = wanted, False
                    continue
            else:
                entry.update(action="rewrite", chosen_by="model")
            if not new_query or new_query.lower() in tried:
                break
            query, rewritten = new_query, True
        if len(relevant) < ENOUGH:
            found.weak_topics.append(topic)
    return found
