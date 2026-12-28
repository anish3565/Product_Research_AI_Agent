import json
import os
import requests
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional
from crewai import LLM, Agent, Crew, Task, Process
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import Field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from patent_fetcher import fetch_patents
from patent_search_tools import search_patents
from patent_trends import trend_report
from research import MAX_TOPICS, research, sub_technologies
from review import ForecastCheck, render_report, strip_think

# Checking Ollama model availability
def check_ollama_availability():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        models = response.json().get("models", [])
        return [model.get("name") for model in models if model.get("name")]
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        return []

# Testing the model with a simple prompt
def test_model(model_name):
    try:
        llm = OllamaLLM(model=model_name, temperature=0.2)
        prompt = ChatPromptTemplate.from_template("Say Hello!")
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({})
        return bool(result)
    except Exception as e:
        if "404" in str(e):
            print(f"\n❌ Model '{model_name}' not found in Ollama. Attempting to pull it now...")
            pull_status = os.system(f"ollama pull {model_name}")
            if pull_status == 0:
                print(f"✅ Successfully pulled '{model_name}'. Retesting...")
                return test_model(model_name)
            else:
                print(f"❌ Failed to pull model '{model_name}'. Please pull it manually.")
        else:
            print(f"⚠️ Error testing model '{model_name}': {e}")
        return False

class LocalChatLLM(LLM):
    """
    CrewAI model that never leaves the assistant with the last word.

    CrewAI adds its feedback on an unusable reply as an assistant message. A
    local model then treats its turn as finished and replies with nothing.
    """

    def call(self, messages, *args, **kwargs):
        if isinstance(messages, list) and messages and messages[-1]["role"] == "assistant":
            messages = [
                *messages,
                {"role": "user", "content": "Continue. Reply in the required format."},
            ]
        reply = super().call(messages, *args, **kwargs)
        return strip_think(reply) if isinstance(reply, str) else reply


def format_search_results(mode, query, top_k, start_date=None, end_date=None,
                          retrieved=None):
    """Search and describe the results as text for an agent."""
    try:
        hits, warning = search_patents(mode, query, top_k, start_date, end_date)
    except Exception as e:
        return f"Error searching patents: {str(e)}"
    if retrieved is not None:
        retrieved.add_hits(hits)

    formatted_results = []
    if warning:
        formatted_results.append(f"Note: {warning}\n")
    for i, hit in enumerate(hits):
        source = hit["_source"]
        formatted_results.append(
            f"{i+1}. Title: {source.get('title', 'N/A')}\n"
            f"   Date: {source.get('publication_date', 'N/A')}\n"
            f"   Patent ID: {source.get('patent_id', 'N/A')}\n"
            f"   Abstract: {source.get('abstract', 'N/A')[:200]}...\n"
        )
    if not hits:
        formatted_results.append("No patents found.")
    return "\n".join(formatted_results)


# Custom tools by extending BaseTool from CrewAI
class PatentSearchTool(BaseTool):
    mode: str = "hybrid"
    retrieved: Any = None

    def _run(self, query: str = None, top_k: int = 10,
             start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        if not query:
            return f"Error: No query provided to {self.name}."
        return format_search_results(self.mode, query, top_k, start_date, end_date,
                                     self.retrieved)


class KeywordSearchTool(PatentSearchTool):
    mode: str = "keyword"
    name: str = "search_patents_keyword"
    description: str = (
        "Find patents whose abstract contains the query words. Best for exact "
        "terms and names. Dates are optional, as YYYY-MM-DD."
    )


class SemanticSearchTool(PatentSearchTool):
    mode: str = "semantic"
    name: str = "search_patents_semantic"
    description: str = (
        "Find patents close in meaning to the query, even with different words. "
        "Dates are optional, as YYYY-MM-DD."
    )


class HybridSearchTool(PatentSearchTool):
    name: str = "search_patents_hybrid"
    description: str = (
        "Find patents by both words and meaning. The best first choice. "
        "Dates are optional, as YYYY-MM-DD."
    )


class AnalyzePatentTrendsTool(BaseTool):
    retrieved: Any = None
    name: str = "analyze_patent_trends"
    description: str = (
        "Count indexed patents per year, per company and per CPC code. Pass "
        "topics as comma separated phrases, such as 'solid electrolyte, silicon "
        "anode', to count each sub-topic too."
    )

    def _run(self, topics: Optional[str] = None) -> str:
        wanted = [t.strip() for t in (topics or "").split(",") if t.strip()]
        try:
            report = trend_report(wanted)
            if self.retrieved is not None:
                self.retrieved.add_note(report)
            return report
        except Exception as e:
            return f"Error analyzing trends: {str(e)}"


# One search and up to two patents, so that one topic cannot use the whole limit.
CALLS_PER_FETCH = 3


class FetchPatentsTool(BaseTool):
    name: str = "fetch_more_patents"
    description: str = (
        "Download more patents from Google Patents and add them to the index. "
        "Use only when searches find too few relevant patents. The number of "
        "downloads in a run is limited."
    )
    # SerpApi calls left in this run.
    calls_left: int = Field(default_factory=lambda: int(os.getenv("SERPAPI_MAX_CALLS", "6")))
    # Patents added during this run.
    downloaded: list = Field(default_factory=list)

    def available(self):
        """Whether a fetch can add anything: one search and one patent at least."""
        return self.calls_left >= 2 and bool(os.getenv("SERP_API_KEY"))

    def fetch(self, query):
        """Returns (added patent IDs, error message or None)."""
        added, calls, error = fetch_patents(query, min(self.calls_left, CALLS_PER_FETCH))
        self.calls_left -= calls
        self.downloaded += added
        return added, error

    def _run(self, query: str = None) -> str:
        if not query:
            return "Error: No query provided to fetch_more_patents."
        if self.calls_left < 2:
            return "The download limit for this run is reached. Work with the patents already found."
        added, error = self.fetch(query)
        if error:
            return f"Error fetching patents: {error}"
        if not added:
            return "No new patents found. Search the existing ones instead."
        return f"Added {len(added)} patents: {', '.join(added)}. Search again to read them."


def prepare_ollama_model(model_name):
    """Check that Ollama can serve the model and return CrewAI's name for it."""
    # Checking if the model exists in Ollama
    available_models = check_ollama_availability()
    if not available_models:
        raise ValueError("No available models found in Ollama. Please ensure Ollama is running and models are installed.")

    # Testing model
    if not test_model(model_name):
        raise ValueError(f"Model '{model_name}' is not working. Please check the model or pull it manually.")

    print("Model found and tested successfully.")

    # CrewAI picks the LiteLLM provider from the prefix. "ollama_chat/" is used
    # because "ollama/" crashes when the last message is from the assistant.
    model_name = model_name.removeprefix("ollama/").removeprefix("ollama_chat/")
    model_name = f"ollama_chat/{model_name}"

    return model_name


# Agent setup
class Retrieved:
    """Everything retrieved during a run: what a forecast may cite and quote."""

    def __init__(self):
        self.patents = {}
        self.notes = []

    def add_hits(self, hits):
        for hit in hits:
            source = hit["_source"]
            self.patents[source.get("patent_id")] = source

    def add_note(self, text):
        self.notes.append(text)

    def data(self):
        patents = [
            f"{i}\n{s.get('publication_date')}\n{s.get('title')}\n{s.get('abstract')}"
            for i, s in self.patents.items()
        ]
        return "\n".join(patents + self.notes)


def create_llm(model_name):
    """
    The agents' model: AGENT_MODEL, for example "gemini/<model name>" or
    "groq/<model name>", if it is set, and otherwise the Ollama model.
    """
    load_dotenv()
    hosted_model = os.getenv("AGENT_MODEL")
    if hosted_model:
        # Hosted models reply 503 or 429 when busy.
        return LocalChatLLM(model=hosted_model, temperature=0.2, num_retries=5)
    return LocalChatLLM(model=prepare_ollama_model(model_name), temperature=0.2)


def build_agents(llm, research_area, retrieved=None, fetch_more=None):
    """The four agents. Each gets only the tools its job needs."""
    keyword_search = KeywordSearchTool(retrieved=retrieved)
    semantic_search = SemanticSearchTool(retrieved=retrieved)
    hybrid_search_tool = HybridSearchTool(retrieved=retrieved)
    trends = AnalyzePatentTrendsTool(retrieved=retrieved)
    fetch_more = fetch_more or FetchPatentsTool()

    def agent(role, goal, backstory, tools):
        return Agent(role=role, goal=goal, backstory=backstory, tools=tools, llm=llm,
                     verbose=True, allow_delegation=False)

    return {
        "director": agent(
            "Research Director",
            f"Coordinate research efforts and define the scope of patent analysis for {research_area}",
            "You are an experienced research director who specializes in technological innovation analysis.",
            [trends],
        ),
        "retriever": agent(
            "Patent Retriever",
            f"Find and retrieve the most relevant patents related to the research area: {research_area}",
            "You are a specialized patent researcher with expertise in information retrieval systems.",
            [keyword_search, semantic_search, hybrid_search_tool, fetch_more],
        ),
        "analyst": agent(
            "Patent Data Analyst",
            f"Analyze patent data to identify trends, patterns, and emerging technologies in {research_area}",
            "You are a data scientist specializing in patent analysis with years of experience in technology forecasting.",
            [trends, hybrid_search_tool],
        ),
        "forecaster": agent(
            "Innovation Forecaster",
            f"Predict future innovations and technologies based on patent trends in {research_area}",
            "You are an expert in technological forecasting with a track record of accurate predictions in emerging technologies.",
            [],
        ),
    }


def create_planning_crew(agents, research_area):
    """The director breaks the research area into sub-technologies."""
    task = Task(
        description=f"""
        Today is {date.today().isoformat()}.
        Define the scope of a patent analysis for: {research_area}
        List the {MAX_TOPICS} most important sub-technologies to research, each as a
        short search phrase.
        """,
        expected_output='JSON only: {"sub_technologies": ["<phrase>"]}',
        agent=agents["director"],
    )
    return Crew(agents=[agents["director"]], tasks=[task], verbose=True,
                process=Process.sequential, cache=False)


def create_analysis_crew(agents, research_area, evidence, counts, check):
    """Retrieval summary, trend analysis and a forecast that is checked."""
    today = f"Today is {date.today().isoformat()}."
    material = f"""
        Evidence, the patents retrieved for this run:
{evidence}

        Counts computed from the index:
{counts}
        """

    task1 = Task(
        description=f"""
        {today}
        Summarize the retrieved patents on {research_area}, grouped by sub-technology.
        Search again only if a sub-technology is clearly missing.
        {material}""",
        expected_output="The key patents grouped by sub-technology, with their patent IDs.",
        agent=agents["retriever"],
    )

    task2 = Task(
        description=f"""
        {today}
        Analyze the patent data on {research_area}: growing and declining areas,
        key companies and emerging sub-technologies. Take every count from the
        counts below or from the analyze_patent_trends tool. Do not count or
        estimate numbers yourself.
        {material}""",
        expected_output="A trend analysis that cites patent IDs and only computed counts.",
        agent=agents["analyst"],
    )

    task3 = Task(
        description=f"""
        {today}
        Forecast innovations in {research_area} for the next 2 to 3 years.
        Every forecast must cite patent IDs from the evidence below. State no
        percentage, quantity or other figure that does not appear in it.
        {material}""",
        expected_output=(
            'JSON only: {"forecasts": [{"technology": "...", "reasoning": "...", '
            '"evidence": ["<patent id>"], "confidence": "low|medium|high"}]}'
        ),
        agent=agents["forecaster"],
        context=[task2],
        guardrail=check.__call__,
        max_retries=check.max_revisions,
    )

    names = ("retriever", "analyst", "forecaster")
    return Crew(agents=[agents[n] for n in names], tasks=[task1, task2, task3],
                verbose=True, process=Process.sequential, cache=False)


def evidence_list(patents):
    return "\n".join(
        f"- {i} ({s.get('publication_date')}) {s.get('title')}: {s.get('abstract', '')[:300]}"
        for i, s in patents.items()
    )


def run_patent_analysis(research_area, model_name="llama2:latest",
                        save_dir="outputs/patent_analysis"):
    """
    Run the patent analysis for the specified research area.

    The report and a trace of the run are saved in save_dir.

    Args:
        research_area (str): The research area to analyze
        model_name (str): Ollama model to use, unless AGENT_MODEL is set

    Returns:
        str: Analysis results
    """
    trace = {"research_area": research_area, "sub_technologies": [], "searches": [],
             "checks": [], "verified": False}
    retrieved = Retrieved()
    check = ForecastCheck(lambda: (retrieved.patents, retrieved.data()))
    fetcher = None
    try:
        llm = create_llm(model_name)
        trace["model"] = llm.model
        # One tool for the search loop and the retriever: they share the limit.
        fetcher = FetchPatentsTool()
        agents = build_agents(llm, research_area, retrieved, fetcher)

        plan = create_planning_crew(agents, research_area).kickoff()
        topics = sub_technologies(plan.raw, research_area)
        trace["sub_technologies"] = topics

        findings = research(
            topics,
            lambda query: search_patents("hybrid", query, 8)[0],
            lambda prompt: llm.call([{"role": "user", "content": prompt}]),
            fetcher=fetcher,
        )
        trace["searches"], trace["weak_topics"] = findings.log, findings.weak_topics

        if not findings.patents:
            report = (
                f"# Innovation forecast: {research_area}\n\nNo relevant patents were "
                "found in the index, so nothing was forecast. See the trace for the searches."
            )
        else:
            retrieved.add_hits({"_source": s} for s in findings.patents.values())
            counts = trend_report(topics)
            retrieved.add_note(counts)
            create_analysis_crew(agents, research_area, evidence_list(findings.patents),
                                 counts, check).kickoff()
            report = render_report(research_area, check, findings.weak_topics, counts,
                                   fetcher.downloaded)
    except Exception as e:
        report = (
            f"Analysis failed: {str(e)}\n\nTroubleshooting tips:\n"
            + "1. Make sure OpenSearch and Ollama are running\n"
            + "2. Pull a compatible model, or set AGENT_MODEL\n"
            + "3. See the trace in the outputs folder"
        )
        trace["error"] = str(e)

    trace["checks"], trace["verified"] = check.history, check.verified
    trace["fetched"] = fetcher.downloaded if fetcher else []
    trace["retrieved"] = sorted(str(i) for i in retrieved.patents)
    folder = Path(save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (folder / f"{name}.md").write_text(report, encoding="utf-8", newline="")
    (folder / f"{name}_trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print("\n============================")
    print("  PATENT ANALYSIS TOOL")
    print("============================\n")

    # 1. Research area input
    research_area = input("Enter the research area to analyze: ").strip()
    if not research_area:
        research_area = "Lithium Battery"

    # 2. Fetch available models dynamically
    models = check_ollama_availability()
    if not models:
        print("❌ No models found in Ollama. Make sure 'ollama serve' is running and models are pulled.")
        exit()

    print("\n📦 Available Ollama Models:")
    for idx, model in enumerate(models):
        print(f"  {idx + 1}. {model}")

    # 3. Prompt user to select one
    selected_index = input(f"\nSelect a model (1-{len(models)}): ").strip()
    if not selected_index.isdigit() or int(selected_index) not in range(1, len(models) + 1):
        print("❌ Invalid selection. Using default model: llama2")
        model_name = "llama2"
    else:
        model_name = models[int(selected_index) - 1]

    # 4. Run the crew-based analysis
    result = run_patent_analysis(research_area, model_name)

    print(result)
    print("\nReport and trace saved in outputs/patent_analysis")
