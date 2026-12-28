import json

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
