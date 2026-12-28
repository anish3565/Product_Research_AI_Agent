"""Checks a forecast against what was retrieved, and writes the report."""
import json
import re
from datetime import date
from typing import List, Literal

from pydantic import BaseModel, Field, ValidationError

MAX_REVISIONS = 2
PATENT_ID = re.compile(r"(?:patent/)?\b([A-Z]{2}\d{6,}[A-Z]\d?)\b(?:/[a-z]{2}\b)?")
NUMBER = r"\d+(?:\.\d+)?"


class Forecast(BaseModel):
    technology: str
    reasoning: str
    evidence: List[str] = Field(min_length=1)
    confidence: Literal["low", "medium", "high"]


class ForecastReport(BaseModel):
    forecasts: List[Forecast] = Field(min_length=1)


def strip_think(text):
    """Remove the reasoning some models put in <think> tags."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Some models leave out the opening tag.
    return text.split("</think>")[-1].strip()


def patent_key(patent_id):
    """'patent/CN1B/en' and 'CN1B' name the same patent."""
    match = PATENT_ID.search(patent_id)
    return match.group(1) if match else patent_id.strip()


def figures(text):
    """
    The numbers stated in a text, as strings; percentages keep their '%'.

    Patent IDs, classification codes and numbers that are part of a name
    (NCM811, Li6PS5Cl, 3D) are not figures.
    """
    text = PATENT_ID.sub(" ", text)
    text = re.sub(r"\b[A-HY]\d{2}[A-Z]\d*(?:/\d+)?", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # '30-50%' states two percentages.
    text = re.sub(rf"({NUMBER})\s*(?:-|–|to)\s*({NUMBER})\s*%", r"\1% - \2%", text)
    found = re.findall(rf"(?<![A-Za-z0-9.])({NUMBER})(\s*%)?(?![A-Za-z0-9]|\.\d)", text)
    return {number + ("%" if percent else "") for number, percent in found}


def read_forecast(text):
    """Parse the model's JSON, with or without surrounding text."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the answer holds no JSON object")
    return ForecastReport.model_validate(json.loads(text[start:end + 1]))


def check_forecast(text, known_ids, data):
    """
    Args:
        text: the forecaster's answer.
        known_ids: patent IDs that were retrieved.
        data: every retrieved text the figures may come from.

    Returns:
        tuple: (ForecastReport or None, list of problems).
    """
    try:
        report = read_forecast(text)
    except (ValueError, ValidationError) as error:
        return None, [f"Not the required JSON: {str(error)[:300]}"]

    known = {patent_key(i) for i in known_ids}
    year = date.today().year
    allowed = figures(data) | {str(y) for y in range(year, year + 4)}

    problems = []
    for item in report.forecasts:
        item.evidence = [patent_key(i) for i in item.evidence]
        words = f"{item.technology} {item.reasoning}"
        cited = set(item.evidence) | set(PATENT_ID.findall(words))
        for unknown in sorted(cited - known):
            problems.append(f"'{item.technology}': {unknown} was not retrieved")
        # The task itself asks about the next 2 to 3 years.
        words = re.sub(r"\b[1-3](?:\s*(?:-|–|to)\s*[1-3])?[- ]years?\b", " ", words)
        for figure in sorted(figures(words) - allowed):
            problems.append(f"'{item.technology}': the figure {figure} is not in the retrieved data")
    return report, problems


class ForecastCheck:
    """
    CrewAI task guardrail. Sends a forecast back with its problems at most
    max_revisions times, then lets it through marked as not verified.
    """

    def __init__(self, evidence, max_revisions=MAX_REVISIONS):
        # evidence() returns (known patent IDs, retrieved text) at check time.
        self.evidence = evidence
        self.max_revisions = max_revisions
        self.rounds = 0
        self.verified = False
        self.problems = []
        self.history = []
        self.report = None
        self.text = ""

    def __call__(self, output):
        text = getattr(output, "raw", output)
        self.rounds += 1
        report, self.problems = check_forecast(text, *self.evidence())
        self.report, self.text = report, text
        self.verified = not self.problems
        self.history.append({"round": self.rounds, "problems": self.problems, "answer": text})
        if self.verified or self.rounds > self.max_revisions:
            return True, text
        # CrewAI replaces the earlier context with this message.
        return False, (
            "Fix these problems and reply with the full JSON again. Cite only patent "
            "IDs from the evidence list, and remove any figure that is not in it.\n- "
            + "\n- ".join(self.problems)
        )


def render_report(research_area, check, weak_topics, counts, fetched=()):
    """The final report, built from the checked forecast and the computed counts."""
    lines = [f"# Innovation forecast: {research_area}", ""]
    if check.verified:
        lines.append(
            "Checked: every cited patent was retrieved and every figure appears in "
            "the retrieved data. The reasoning itself is not checked."
        )
    else:
        lines.append(f"**NOT FULLY VERIFIED** after {check.rounds - 1} revisions:")
        lines += [f"- {p}" for p in check.problems]
    lines.append("")
    if check.report:
        for number, item in enumerate(check.report.forecasts, 1):
            lines += [
                f"{number}. **{item.technology}** (confidence: {item.confidence})",
                f"   {item.reasoning}",
                f"   Evidence: {', '.join(item.evidence)}",
                "",
            ]
    else:
        lines += [check.text, ""]
    if weak_topics:
        lines += ["## Weak evidence", "Too few relevant patents were found for: "
                  + ", ".join(weak_topics), ""]
    if fetched:
        lines += [f"Patents downloaded during this run: {', '.join(fetched)}", ""]
    lines += ["## Counts computed from the index", "```", counts, "```"]
    return "\n".join(lines)
