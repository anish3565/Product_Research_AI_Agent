import json

import pytest

import ingestion
import opensearch_client


@pytest.mark.parametrize(
    "raw, grouped",
    [
        ("Contemporary Amperex Technology Co Ltd", "Contemporary Amperex Technology"),
        ("Contemporary Amperex Technology Hong Kong Ltd", "Contemporary Amperex Technology"),
        ("Robert Bosch GmbH", "Robert Bosch"),
        ("Ionblock Co ltd", "Ionblock"),
        ("GM Global Technology Operations LLC", "GM Global Technology Operations"),
    ],
)
def test_company_name_variants_are_counted_as_one(raw, grouped):
    assert ingestion.company_name(raw) == grouped


def record_for(tmp_path, monkeypatch, data):
    monkeypatch.setattr(ingestion, "get_embedding", lambda text: [0.1])
    (tmp_path / "patent.json").write_text(json.dumps(data), encoding="utf-8")
    return ingestion.load_patent_data(str(tmp_path))[0]


def test_indexed_record_keeps_company_inventor_claim_and_cpc_fields(tmp_path, monkeypatch):
    record = record_for(tmp_path, monkeypatch, {
        "title": "Anode",
        "abstract": "An anode.",
        "publication_date": "2025-01-02",
        "search_parameters": {"patent_id": "patent/X1/en"},
        "assignees": ["Acme Co Ltd", "Acme Hong Kong Ltd"],
        "inventors": [{"name": "A. Person"}],
        "claims": ["1. A cell.", "2. The cell of claim 1."],
        "classifications": [
            {"code": "H01M", "leaf": False, "is_cpc": True},
            {"code": "H01M10/052", "leaf": True, "is_cpc": True},
            {"code": "Y99", "leaf": True, "is_cpc": False},
        ],
    })

    assert record["assignees"] == ["Acme"]
    assert record["inventors"] == ["A. Person"]
    assert record["claims"] == ["1. A cell.", "2. The cell of claim 1."]
    assert record["cpc_codes"] == ["H01M10/052"]


def test_missing_fields_are_left_empty_not_invented(tmp_path, monkeypatch):
    record = record_for(tmp_path, monkeypatch, {"title": "T", "abstract": "A"})

    for field in ("assignees", "inventors", "claims", "cpc_codes"):
        assert record[field] == []


def test_index_mapping_can_count_companies_and_codes(monkeypatch):
    created = {}

    class Indices:
        def exists(self, index):
            return False

        def create(self, index, body):
            created.update(body["mappings"]["properties"])

    class Client:
        indices = Indices()

    import embeddings

    monkeypatch.setattr(embeddings, "get_embedding", lambda text: [0.1])
    opensearch_client.create_index_if_not_exists(Client(), "patents")

    assert created["assignees"]["type"] == "keyword"
    assert created["cpc_codes"]["type"] == "keyword"
    assert created["claims"]["type"] == "text"
