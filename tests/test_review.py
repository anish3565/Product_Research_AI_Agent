import json

import pytest

import review

DATA = (
    "Patent ID: patent/CN111111111B/en\nDate: 2025-03-01\n"
    "The anode keeps 80% capacity after 500 cycles at 4.5 V.\n"
    "Patents per publication year: 2024: 14, 2025: 8"
)
KNOWN = {"CN111111111B"}


def forecast(reasoning="Anode work continues.", evidence=("CN111111111B",), **extra):
    item = {"technology": "Silicon anodes", "reasoning": reasoning,
            "evidence": list(evidence), "confidence": "medium", **extra}
    return json.dumps({"forecasts": [item]})


def problems(text):
    return review.check_forecast(text, KNOWN, DATA)[1]


def test_supported_forecast_passes():
    parsed, found = review.check_forecast(forecast(), KNOWN, DATA)

    assert found == []
    assert parsed.forecasts[0].evidence == ["CN111111111B"]


def test_json_inside_a_code_fence_is_read():
    assert problems(f"```json\n{forecast()}\n```") == []


def test_full_patent_id_form_is_accepted():
    assert problems(forecast(evidence=["patent/CN111111111B/en"])) == []


@pytest.mark.parametrize("text", ["no json here", '{"forecasts": []}',
                                  forecast(confidence="certain")])
def test_wrong_structure_is_rejected(text):
    assert problems(text)


def test_forecast_without_evidence_is_rejected():
    assert problems(forecast(evidence=[]))


def test_patent_that_was_not_retrieved_is_rejected():
    assert "US9999999B2" in problems(forecast(evidence=["US9999999B2"]))[0]


def test_unretrieved_patent_named_in_the_reasoning_is_rejected():
    assert "US9999999B2" in problems(forecast("As US9999999B2 shows."))[0]


@pytest.mark.parametrize("claim, figure", [
    ("Energy density rises by 30-50% over graphite.", "30%"),
    ("Cells will reach 400 Wh/kg.", "400"),
    ("Capacity retention of 95%.", "95%"),
    ("Cycle life of 1,200 cycles.", "1200"),
    ("14% of filings.", "14%"),
])
def test_figure_that_is_not_in_the_data_is_rejected(claim, figure):
    assert any(figure in p for p in problems(forecast(claim)))


@pytest.mark.parametrize("claim", [
    "Retention of 80% after 500 cycles at 4.5 V.",
    "Filings went from 14 in 2024 to 8 in 2025.",
    "Li6PS5Cl electrolytes, NCM811 cathodes and 3D structures (H01M10/052).",
    "Expected within the next 2-3 years.",
    "Building on CN111111111B.",
])
def test_figures_from_the_data_names_and_the_horizon_pass(claim):
    assert problems(forecast(claim)) == []


def test_years_of_the_forecast_window_are_allowed():
    year = review.date.today().year

    assert problems(forecast(f"Products by {year + 2}.")) == []


def test_revisions_are_limited_then_marked_not_verified():
    check = review.ForecastCheck(lambda: (KNOWN, DATA), max_revisions=2)
    bad = forecast("Density up 45%.")

    first, second, third = check(bad), check(bad), check(bad)

    assert first[0] is False and "45%" in first[1]
    assert second[0] is False
    assert third == (True, bad)
    assert check.verified is False and check.rounds == 3


def test_passing_forecast_is_marked_verified():
    check = review.ForecastCheck(lambda: (KNOWN, DATA))

    assert check(forecast())[0] is True
    assert check.verified is True and check.problems == []


def test_thinking_tags_are_removed():
    assert review.strip_think("<think>hmm 5</think>\nAnswer") == "Answer"
    assert review.strip_think("stray reasoning</think>Answer") == "Answer"
    assert review.strip_think("Answer") == "Answer"


def test_report_shows_status_evidence_and_problems():
    check = review.ForecastCheck(lambda: (KNOWN, DATA), max_revisions=0)
    check(forecast("Density up 45%."))

    report = review.render_report("Lithium Battery", check, ["solid electrolyte"], "Counts from 2 patents.")

    assert "NOT FULLY VERIFIED" in report and "45%" in report
    assert "1. **Silicon anodes** (confidence: medium)" in report
    assert "CN111111111B" in report
    assert "solid electrolyte" in report and "Counts from 2 patents." in report
