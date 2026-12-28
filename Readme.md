# Product Research AI Agent: Agentic RAG & Patent Intelligence

A research assistant for patent data. It searches a patent collection by keyword, by meaning, or both, and has a team of four agents that turn search results into a trend analysis and a forecast of where a technology is heading. It is meant for R&D and product teams exploring a technology area.

Search runs on your own machine with OpenSearch in Docker and embeddings through Ollama. The agents use a local Ollama model by default, or a hosted model if you set one. It has a command-line menu and a Streamlit app.

> **Current state:** data ingestion and search work. The four-agent report finishes with a hosted model (tested with `gemini/gemini-3.5-flash-lite`). It did **not** finish with the local model tested (`llama3.2:3b`). A check rejects forecasts that cite patents that were not retrieved or state figures that are not in the retrieved data. It does not check the reasoning.

---

## What it does

- **Three ways to search** a patent index: keyword, semantic (vector) and hybrid (both together).
- **Four-agent analysis** with CrewAI: a research plan, patent retrieval, trend analysis and an innovation forecast for a research area you type in, for example "Lithium Battery".
- **Trend counts:** patents per year, per company, per CPC code and per sub-topic, counted by OpenSearch and not by a model.
- **Fetching during a run:** when a topic stays weak, the run can download a few more patents, within a call limit.
- **Re-searching weak topics:** each sub-technology is searched up to three times, with a rewritten query while fewer than three relevant patents are found, or new patents are downloaded.
- **Checked forecast:** structured output (technology, reasoning, evidence patent IDs, confidence), checked against what was retrieved.
- **Run trace:** every run saves its report and a JSON trace of searches and checks in `outputs/patent_analysis/`.
- **Step-by-step exploration:** repeats a keyword search, adding the top result's title to the query each round.
- **Data collection:** pulls patent records and their citations from Google Patents through SerpAPI and saves them as JSON.
- **Two interfaces:** a CLI menu and a Streamlit app. Both can save the analysis report as a text file.

![System status page](assets/4.%20System%20Status.png)

---

## How it works

```mermaid
flowchart LR
    A[SerpAPI / Google Patents] -->|JSON files| B[ingestion.py]
    B -->|abstract + embedding| C[(OpenSearch index: patents)]
    C --> D[patent_search_tools.py<br/>keyword, semantic, hybrid]
    D --> U[CLI or Streamlit search]
    E[Director lists<br/>sub-technologies] --> R[Search loop<br/>up to 3 rounds each]
    D --> R
    R --> S[Retriever → Analyst → Forecaster]
    C --> T[patent_trends.py<br/>counts]
    T --> S
    S --> K{Check}
    K -->|problems, at most twice| S
    K --> G[Report + trace]
    R -->|patent_fetcher.py, capped| A
    A -->|new patents| C
```

1. `information_collector.py` fetches patent records and citations from SerpAPI and saves them as JSON.
2. `ingestion.py` reads the JSON files, creates an embedding for each abstract (`nomic-embed-text:v1.5` through Ollama) and indexes them in OpenSearch.
3. `patent_search_tools.py` provides keyword, semantic and hybrid search for the apps and the agents. Hybrid search runs both and merges the two lists by rank.
4. `patent_crew.py` runs the analysis:
   - The director lists up to four sub-technologies.
   - `research.py` searches each one, for at most three rounds. The model picks the relevant results and, while there are fewer than three, chooses to rewrite the query, fetch new patents or stop. If a rewritten query turns up nothing new, the code fetches even if the model did not ask (the model tested rarely does). Topics still short are reported as weak evidence.
   - The retriever, analyst and forecaster work from that evidence and the computed counts.
   - `review.py` checks the forecast: valid structure, every cited patent ID retrieved, and every figure present in the retrieved data (years of the forecast window excepted). A failing forecast goes back at most twice; after that the report is marked **not fully verified**.

### The agent team

| Agent | Task it is given | Tools |
|---|---|---|
| Research Director | List the sub-technologies to research | trend counts |
| Patent Retriever | Summarize the retrieved patents by sub-technology, searching again if one is missing | keyword, semantic and hybrid search; fetch more patents |
| Patent Data Analyst | Look for growing and declining areas, key companies and emerging sub-technologies | trend counts, hybrid search |
| Innovation Forecaster | Forecast the next 2 to 3 years, citing patent IDs for every item | none |

All four agents share one model. Which tools an agent actually calls is up to the model.

---

## Tech stack

| Component | Used for |
|---|---|
| Python | Core language |
| CrewAI | Agents and task flow |
| LangChain (core, Ollama) | Model calls and prompts |
| Ollama | Local language and embedding models |
| OpenSearch 2.11 (Docker) | Keyword and vector search |
| SerpAPI | Fetching Google Patents records |
| Streamlit | Web interface |

---

## Quickstart

**You need:** Python 3.10 to 3.13, Docker, [Ollama](https://ollama.com) and a [SerpAPI](https://serpapi.com) key.

Tested on Windows 11 with PowerShell and Python 3.11. macOS and Linux are not tested.

```powershell
# 1. Install
git clone https://github.com/anish3565/Product_Research_AI_Agent.git
cd Product_Research_AI_Agent
python -m venv venv
.\venv\Scripts\Activate.ps1       # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# 2. Start OpenSearch
docker compose up -d opensearch

# 3. Pull the models (the embedding model is required)
ollama pull nomic-embed-text:v1.5
ollama pull llama3.2:3b
```

**4. Add your key.** Create a file named `.env` in the project folder, in a text editor, with this line and your key after the `=`:

```
SERP_API_KEY=
```

Git ignores this file. Never commit it.

Optional settings for the same file:

| Name | What it does |
|---|---|
| `AGENT_MODEL` | Runs the agents on a hosted model, for example `gemini/gemini-3.5-flash-lite`. Without it they use the Ollama model you pick. |
| `GEMINI_API_KEY` | Needed when `AGENT_MODEL` is a Gemini model. |
| `SERPAPI_MAX_CALLS` | The most SerpAPI calls one analysis run may make to fetch patents. Default 6, and at most 3 per fetch. Set 0 to turn fetching off. |

With a hosted model, prompts that contain patent text are sent to that provider. Ollama still has to be running. Groq models have not been tried.

```powershell
# 5. Collect and index patents
python information_collector.py   # asks for a query and a folder; use "results" as the folder
python ingestion.py               # reads "results" and rebuilds the "patents" index

# 6. Run
python agentic_rag.py             # command-line menu
streamlit run streamlit_app.py    # web app
```

Notes:
- `information_collector.py` has not been tested in this setup. It makes one API call for the search, one per patent found and one per patent each of them cites, which can use a large part of a free SerpAPI quota in one run.
- `ingestion.py` deletes and recreates the `patents` index every time it runs. If your index was built before company names and CPC codes were stored, run it again, or the trend counts for them will be empty.
- Company names are grouped by dropping legal endings ("Co Ltd", "GmbH") and "Hong Kong". Other spellings of one company are counted separately.
- A sub-topic counts a patent only if its abstract contains all the words of the topic.
- The figure check compares numbers as written. It cannot tell whether a number that does appear in the data is used correctly, and claims without numbers, such as "filings are accelerating", pass.
- With `SERP_API_KEY` set, an analysis run can spend SerpAPI calls and add patents to your index and `results/`. The report and trace list what was downloaded.
- Fetching takes the results in the order Google Patents returns them, so some may be off topic. It asks only for patents published in the last 3 years. What it downloads is saved in `results/`.
- On Windows, `ingestion.py` fails with `UnicodeEncodeError` if its output is redirected to a file. Set `$env:PYTHONIOENCODING = "utf-8"` first. A normal terminal is fine.
- OpenSearch is expected on `localhost:9200` and Ollama on `localhost:11434`. The compose file turns OpenSearch security off, so keep it on your own machine.
- The apps suggest `llama2:latest` by default. Enter `llama3.2:3b`, or another model you have pulled.
- `docker compose up -d` without a service name also starts OpenSearch Dashboards.

---

## Example

A real keyword search over 25 patents returned for "lithium battery" (published 2024 or later). In `agentic_rag.py`, choose option 2, then search type 1.

```
Enter search query: solid state electrolyte

Found 7 results:
1. Solid state battery with capacitor auxiliary interlayer
   Date: 2024-05-10
   Patent ID: patent/CN112242564B/en
2. Battery cell with anode protection layer
   Date: 2024-04-16
   Patent ID: patent/CN110710024B/en
3. Lithium-ion battery, and related battery module, battery pack, and apparatus
   Date: 2026-11-05
   Patent ID: patent/US20260351678A1/en
```

The output is shortened: scores, abstracts and the other four results are left out.

---

## Tests and evaluation

The tests need no OpenSearch, Ollama or API key, and GitHub Actions runs them on every pull request.

```powershell
pip install pytest
python -m pytest
```

`eval/run_eval.py` measures retrieval: for each query in `eval/queries.json`, whether at least one patent you expect is in the top 5 results of keyword, semantic and hybrid search. The expected IDs are **left empty**, so there are no scores yet. To get them, list your indexed patents, write the IDs that answer each query into the file, then run it:

```powershell
python eval/run_eval.py --list
python eval/run_eval.py
```

Choose the IDs by reading the patents, not by copying search results, or the score only measures that search. The IDs refer to your own collected data.

---

## Project layout

```
agentic_rag.py           CLI menu
streamlit_app.py         Streamlit app
patent_analyzer_app.py   Older CLI menu (its embedding status check fails on a wrong import)
patent_crew.py           Agents, tasks and the CrewAI pipeline
patent_search_tools.py   Keyword, semantic, hybrid and query-expansion search
research.py              Search loop that rewrites weak queries or fetches patents
review.py                Forecast check and report
patent_trends.py         Trend counts with OpenSearch aggregations
patent_fetcher.py        Capped SerpAPI fetch used during a run
information_collector.py Fetches patents and citations from SerpAPI
ingestion.py             Embeds abstracts and indexes them in OpenSearch
opensearch_client.py     Connection and index mapping
embeddings.py            Embeddings through Ollama
helper.py                SerpAPI helpers
dev.ipynb                Early experiments
docker-compose.yml       OpenSearch and OpenSearch Dashboards
tests/                   Tests that need no OpenSearch or Ollama
eval/                    Test queries and the retrieval hit rate script
.github/workflows/       Runs the tests on pull requests
assets/                  Screenshots
```

---

## Status and roadmap

This is a prototype. What is built is described above. What is planned next:

- [ ] Get the agent report to finish reliably with a local model
- [x] Give the agents keyword, semantic and hybrid search
- [x] Replace the placeholder trend tool with real counts from OpenSearch (patents per year, per company, per sub-topic)
- [x] Let the agents call SerpAPI, with a limit, when the index has too little data on a topic
- [x] Let the retriever check its own results and rewrite its query, with a check of forecasts against patent IDs and figures
- [x] Run the tests in CI
- [ ] Retrieval evaluation: the script is ready, the expected patent IDs are not filled in yet
- [ ] Add a small sample dataset so the project runs without a SerpAPI key



---

## Author

**Anish Tripathi**
[GitHub](https://github.com/anish3565) · [LinkedIn](https://www.linkedin.com/in/anishtri) · [anish.tripathi.work@gmail.com](mailto:anish.tripathi.work@gmail.com)
