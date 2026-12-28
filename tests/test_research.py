import json

import pytest

from conftest import hit

import research


def reply(relevant, new_query=""):
    return json.dumps({"relevant": relevant, "new_query": new_query})


class Fake:
    """Search results by query, and the model's replies in order."""

    def __init__(self, results, replies):
        self.results, self.replies = results, list(replies)
        self.queries, self.prompts = [], []

    def search(self, query):
        self.queries.append(query)
        return [hit(i) for i in self.results.get(query, [])]

    def ask(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def run(fake, topics=("anode",), **options):
    return research.research(list(topics), fake.search, fake.ask, **options)


def test_enough_relevant_patents_stop_after_one_search():
    fake = Fake({"anode": ["A", "B", "C"]}, [reply(["A", "B", "C"])])

    found = run(fake)

    assert fake.queries == ["anode"]
    assert set(found.patents) == {"A", "B", "C"} and found.weak_topics == []


def test_weak_results_are_searched_again_with_the_rewritten_query():
    fake = Fake({"anode": ["A"], "silicon anode": ["B", "C"]},
                [reply(["A"], "silicon anode"), reply(["B", "C"])])

    found = run(fake)

    assert fake.queries == ["anode", "silicon anode"]
    assert set(found.patents) == {"A", "B", "C"} and found.weak_topics == []


def test_search_stops_after_three_rounds_and_the_topic_is_marked_weak():
    fake = Fake({}, [reply([], "q2"), reply([], "q3"), reply([], "q4")])

    found = run(fake)

    assert fake.queries == ["anode", "q2", "q3"]
    assert found.weak_topics == ["anode"]


def test_a_repeated_query_ends_the_search():
    fake = Fake({}, [reply([], "anode")])

    assert run(fake).weak_topics == ["anode"]
    assert fake.queries == ["anode"]


def test_only_patents_the_search_returned_can_become_evidence():
    fake = Fake({"anode": ["A"]}, [reply(["A", "INVENTED"])])

    assert set(run(fake).patents) == {"A"}


def test_an_unreadable_reply_keeps_nothing_and_stops():
    fake = Fake({"anode": ["A"]}, ["I think they look good"])

    found = run(fake)

    assert found.patents == {} and found.weak_topics == ["anode"]


def test_a_failing_search_is_logged_not_raised():
    def broken(query):
        raise ConnectionError("down")

    found = research.research(["anode"], broken, lambda prompt: "")

    assert found.weak_topics == ["anode"] and "down" in found.log[0]["error"]


def test_every_round_is_logged():
    fake = Fake({"anode": ["A"]}, [reply(["A"], "q2"), reply([])])

    log = run(fake).log

    assert [(r["topic"], r["round"], r["query"]) for r in log] == [
        ("anode", 1, "anode"), ("anode", 2, "q2")]
    assert log[0]["relevant"] == ["A"] and log[0]["results"] == ["A"]


def test_sub_technologies_are_read_from_the_directors_answer():
    text = 'Plan:\n```json\n{"sub_technologies": ["anode", "electrolyte", "a", "b", "c"]}\n```'

    assert research.sub_technologies(text, "Lithium Battery") == ["anode", "electrolyte", "a", "b"]


def test_an_unreadable_plan_falls_back_to_the_research_area():
    assert research.sub_technologies("no list", "Lithium Battery") == ["Lithium Battery"]


class Fetcher:
    """Adds patents to the fake index when asked."""

    def __init__(self, fake, adds=(), error=None, available=True):
        self.fake, self.adds, self.error = fake, list(adds), error
        self.open = available
        self.queries = []

    def available(self):
        return self.open

    def fetch(self, query):
        self.queries.append(query)
        if self.adds:
            self.fake.results.setdefault(query, []).extend(self.adds)
        return self.adds, self.error


def action(name, new_query="", relevant=()):
    return json.dumps({"relevant": list(relevant), "action": name, "new_query": new_query})


def test_the_model_can_fetch_patents_and_the_same_query_is_searched_again():
    fake = Fake({}, [action("fetch"), reply(["A", "B", "C"])])
    fetcher = Fetcher(fake, adds=["A", "B", "C"])

    found = run(fake, fetcher=fetcher)

    assert fetcher.queries == ["anode"]
    assert fake.queries == ["anode", "anode"]
    assert set(found.patents) == {"A", "B", "C"} and found.weak_topics == []
    assert found.fetched == ["A", "B", "C"]
    assert found.log[0]["action"] == "fetch" and found.log[0]["fetched"] == ["A", "B", "C"]


def test_fetching_uses_the_new_query_when_one_is_given():
    fake = Fake({}, [action("fetch", "silicon anode"), reply([])])
    fetcher = Fetcher(fake, adds=["A"])

    run(fake, fetcher=fetcher)

    assert fetcher.queries == ["silicon anode"]
    assert fake.queries == ["anode", "silicon anode"]


def test_a_fetch_that_finds_nothing_ends_the_topic():
    fake = Fake({}, [action("fetch")])

    found = run(fake, fetcher=Fetcher(fake))

    assert fake.queries == ["anode"] and found.weak_topics == ["anode"]


def test_a_failed_fetch_is_logged_and_a_new_query_is_still_tried():
    fake = Fake({}, [action("fetch", "q2"), reply([])])
    fetcher = Fetcher(fake, error="SerpApi returned HTTP 429")

    found = run(fake, fetcher=fetcher)

    assert found.log[0]["fetch_error"] == "SerpApi returned HTTP 429"
    assert fake.queries == ["anode", "q2"]


def test_nothing_is_fetched_after_the_last_search():
    fake = Fake({"anode": ["A"], "q2": ["B"]},
                [action("rewrite", "q2", ["A"]), action("rewrite", "q3", ["B"]), action("fetch")])
    fetcher = Fetcher(fake, adds=["C"])

    run(fake, fetcher=fetcher)

    assert fetcher.queries == []
    assert "fetch" not in fake.prompts[-1]


def test_nothing_is_fetched_once_there_is_enough_evidence():
    fake = Fake({"anode": ["A", "B", "C"]}, [action("fetch", relevant=["A", "B", "C"])])
    fetcher = Fetcher(fake, adds=["D"])

    run(fake, fetcher=fetcher)

    assert fetcher.queries == []


@pytest.mark.parametrize("available", [None, False])
def test_fetching_is_not_offered_when_it_is_not_possible(available):
    fake = Fake({}, [action("fetch", "q2"), reply([])])
    fetcher = None if available is None else Fetcher(fake, adds=["A"], available=False)

    run(fake, fetcher=fetcher)

    assert "fetch" not in fake.prompts[0]
    assert fake.queries == ["anode", "q2"]
    assert fetcher is None or fetcher.queries == []


def test_the_model_can_stop_early():
    fake = Fake({}, [action("stop", "q2")])

    assert run(fake).weak_topics == ["anode"]
    assert fake.queries == ["anode"]


def test_the_model_is_told_what_earlier_searches_already_found():
    fake = Fake({"anode": ["A"], "q2": ["A"]}, [reply(["A"], "q2"), reply(["A"], "q3"), reply([])])

    run(fake)

    assert "Earlier queries" not in fake.prompts[0]
    assert "Earlier queries for this sub-technology: 'anode'" in fake.prompts[1]
    assert "Relevant patents found by them: 1" in fake.prompts[1]
    assert "'anode', 'q2'" in fake.prompts[2]


def test_a_rewrite_that_finds_nothing_new_leads_to_a_fetch_even_unasked():
    # In live runs the model kept choosing "rewrite", however little it found.
    fake = Fake({"anode": ["A"], "q2": ["A"]},
                [action("rewrite", "q2", ["A"]), action("rewrite", "q3", ["A"]),
                 action("rewrite", relevant=["B", "C"])])
    fetcher = Fetcher(fake, adds=["B", "C"])

    found = run(fake, fetcher=fetcher)

    assert fetcher.queries == ["q3"]
    assert [r.get("chosen_by") for r in found.log] == ["model", "rule", None]
    assert found.weak_topics == []


def test_a_stop_from_the_model_is_not_overridden_by_the_rule():
    fake = Fake({}, [action("rewrite", "q2"), action("stop")])
    fetcher = Fetcher(fake, adds=["A"])

    run(fake, fetcher=fetcher)

    assert fetcher.queries == []
