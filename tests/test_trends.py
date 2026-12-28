import pytest

import patent_trends
from patent_crew import AnalyzePatentTrendsTool


def buckets(*pairs, key="key"):
    return {"buckets": [{key: k, "doc_count": n} for k, n in pairs]}


class FakeAggregations:
    def __init__(self):
        self.body = None
        self.error = None

    def search(self, index, body):
        self.body = body
        if self.error:
            raise self.error
        aggregations = {
            "years": buckets(("2024", 14), ("2025", 8), key="key_as_string"),
            "assignees": buckets(("Acme", 9), ("Bolt", 2)),
            "cpc_codes": buckets(("H01M10/052", 7)),
        }
        if "topics" in body["aggs"]:
            aggregations["topics"] = {"buckets": {
                "solid electrolyte": {"doc_count": 3,
                                      "years": buckets(("2024", 1), ("2025", 2), key="key_as_string")},
            }}
        return {"hits": {"total": {"value": 22}}, "aggregations": aggregations}


@pytest.fixture
def index(monkeypatch):
    fake = FakeAggregations()
    monkeypatch.setattr(patent_trends, "get_opensearch_client", lambda host, port: fake)
    return fake


def test_counts_come_from_the_index(index):
    report = AnalyzePatentTrendsTool()._run()

    assert "22 patents" in report
    assert "2024: 14" in report and "2025: 8" in report
    assert "Acme: 9" in report
    assert "H01M10/052: 7" in report


def test_year_on_year_change_is_computed_here_not_by_the_model(index):
    assert "2024 to 2025: -6" in AnalyzePatentTrendsTool()._run()


def test_each_sub_topic_gets_its_own_counts(index):
    report = AnalyzePatentTrendsTool()._run(topics="solid electrolyte")

    filters = index.body["aggs"]["topics"]["filters"]["filters"]
    assert filters["solid electrolyte"]["match"]["abstract"]["operator"] == "and"
    assert "solid electrolyte: 3 patents (2024: 1, 2025: 2); 2024 to 2025: +1" in report


def test_report_says_what_the_counts_cover(index):
    assert "only the patents in this index" in AnalyzePatentTrendsTool()._run()


def test_failure_is_reported_as_an_error(index):
    index.error = ConnectionError("down")

    assert AnalyzePatentTrendsTool()._run().startswith("Error analyzing trends:")


def test_sub_topic_years_line_up_with_the_index_years(index, monkeypatch):
    original = index.search

    def only_older_matches(index, body):
        response = original(index, body)
        response["aggregations"]["topics"]["buckets"] = {
            "silicon anode": {"doc_count": 1, "years": buckets(("2024", 1), key="key_as_string")},
        }
        return response

    index.search = only_older_matches

    report = AnalyzePatentTrendsTool()._run(topics="silicon anode")

    assert "silicon anode: 1 patents (2024: 1, 2025: 0); 2024 to 2025: -1" in report
