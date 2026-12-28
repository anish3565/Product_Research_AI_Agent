# Product Research AI Agent: Agentic RAG & Patent Intelligence

A research assistant for patent data. It searches a patent collection by keyword, by meaning, or both, and has a team of four agents that turns search results into a trend analysis and a forecast of where a technology is heading. It is meant for R&D and product teams exploring a technology area.

It runs on your own machine: local models through Ollama, search through OpenSearch in Docker. It has a command-line menu and a Streamlit app.

> **Current state:** data ingestion, search and both apps work. The four-agent report **does not finish** yet with the local model tested (`llama3.2:3b`).

---

## What it does

- **Three ways to search** a patent index: keyword, semantic (vector) and hybrid (both together).
- **Four-agent analysis** with CrewAI: a research plan, patent retrieval, trend analysis and an innovation forecast for a research area you type in, for example "Lithium Battery".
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
    C --> T[Agent search tools<br/>keyword match on abstracts]
    T --> E[Director → Retriever → Analyst → Forecaster]
    E --> G[Report]
```

1. `information_collector.py` fetches patent records and citations from SerpAPI and saves them as JSON.
2. `ingestion.py` reads the JSON files, creates an embedding for each abstract (`nomic-embed-text:v1.5` through Ollama) and indexes them in OpenSearch.
3. `patent_search_tools.py` provides keyword, semantic and hybrid search for the two apps.
4. `patent_crew.py` builds the agent team. Its own search tools use keyword search only. The four tasks run one after another, with no step that checks the result.

### The agent team

| Agent | Task it is given |
|---|---|
| Research Director | Define the scope: key technology areas, time period (last 3 years), aspects to analyze |
| Patent Retriever | Search the index and summarize what it finds, grouped by sub-technology |
| Patent Data Analyst | Look for growing and declining areas, key companies and emerging sub-technologies |
| Innovation Forecaster | Predict likely breakthroughs for the next 2 to 3 years and R&D directions, with reasons |

All four agents share the Ollama model you pick at run time and the same three tools. One of them, the trend tool, is a placeholder that returns its input.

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
- `ingestion.py` deletes and recreates the `patents` index every time it runs.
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

## Project layout

```
agentic_rag.py           CLI menu
streamlit_app.py         Streamlit app
patent_analyzer_app.py   Older CLI menu (its embedding status check fails on a wrong import)
patent_crew.py           Agents, tasks and the CrewAI pipeline
patent_search_tools.py   Keyword, semantic, hybrid and iterative search
information_collector.py Fetches patents and citations from SerpAPI
ingestion.py             Embeds abstracts and indexes them in OpenSearch
opensearch_client.py     Connection and index mapping
embeddings.py            Embeddings through Ollama
helper.py                SerpAPI helpers
dev.ipynb                Early experiments
docker-compose.yml       OpenSearch and OpenSearch Dashboards
assets/                  Screenshots
```

---

## Status and roadmap

This is a prototype. What is built is described above. What is planned next:

- [ ] Get the agent report to finish reliably with a local model
- [ ] Give the agents the semantic and hybrid search, not just keyword search
- [ ] Replace the placeholder trend tool with real counts from OpenSearch (patents per year, per sub-topic)
- [ ] Let the retriever check its own results and rewrite its query, with a reviewer step that checks forecasts against patent IDs
- [ ] Let the agents call SerpAPI when the index has too little data on a topic
- [ ] Add tests and a small retrieval evaluation
- [ ] Add a small sample dataset so the project runs without a SerpAPI key

---

## Author

**Anish Tripathi**
[GitHub](https://github.com/anish3565) · [LinkedIn](https://www.linkedin.com/in/anishtri) · [anish.tripathi.work@gmail.com](mailto:anish.tripathi.work@gmail.com)
