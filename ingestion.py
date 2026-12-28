import json
import os
import re

import tiktoken

from embeddings import get_embedding
from opensearch_client import create_index_if_not_exists, get_opensearch_client


# Legal endings and offices that split one company into several names.
COMPANY_SUFFIX = re.compile(
    r"(?:[\s,]+(?:co|ltd|limited|inc|corp|corporation|company|llc|gmbh|ag|kk|hong kong)\.?)+$",
    re.IGNORECASE,
)


def company_name(assignee):
    """'Acme Co Ltd' and 'Acme Hong Kong Ltd' are both 'Acme'."""
    return COMPANY_SUFFIX.sub("", assignee).strip() or assignee


def build_record(data):
    """The document to index for one patent, as SerpApi returns it."""
    title = data.get("title")
    pdf = data.get("pdf")
    publication_date = data.get("publication_date")
    patent_id = data.get("search_parameters", {}).get("patent_id", None)
    abstract = data.get("abstract", "")
    token_count = len(
        tiktoken.encoding_for_model("gpt-3.5-turbo").encode(abstract)
    )
    embedding = get_embedding(abstract)

    return {
        "title": title,
        "pdf": pdf,
        "publication_date": publication_date,
        "patent_id": patent_id,
        "abstract": abstract,
        "token_count": token_count,
        "assignees": sorted({company_name(a) for a in data.get("assignees", [])}),
        "inventors": [i["name"] for i in data.get("inventors", []) if i.get("name")],
        "claims": data.get("claims", []),
        "cpc_codes": [
            c["code"]
            for c in data.get("classifications", [])
            if c.get("leaf") and c.get("is_cpc")
        ],
        "embedding": embedding,
    }


def load_patent_data(dir_path):
    """
    Load patent data from JSON files in the specified directory.

    Args:
        dir_path (str): Path to the directory containing JSON files.

    Returns:
        list: A list of dictionaries containing patent data.
    """
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"The directory '{dir_path}' does not exist.")

    all_files = os.listdir(dir_path)
    chunks = []

    for file in all_files:
        if file.endswith(".json"):
            file_path = os.path.join(dir_path, file)
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            chunks.append(build_record(data))

    return chunks


# Index opensearch data
def index_patent_data(client, index_name, patent_data):
    """
    Index patent data into OpenSearch.

    Args:
        client: OpenSearch client instance.
        index_name (str): Name of the index to store the patent data.
        patent_data (list): List of dictionaries containing patent data.
    """
    for patent in patent_data:
        client.index(index=index_name, body=patent)
    print(f"Indexed {len(patent_data)} patents into '{index_name}' index.")


if __name__ == "__main__":
    dir_path = "results"

    host = "localhost"
    port = 9200
    client = get_opensearch_client(host, port)
    index_name = "patents"
    create_index_if_not_exists(client, index_name)

    try:
        patent_data = load_patent_data(dir_path)
        print(f"Loaded {len(patent_data)} patents from '{dir_path}'")

        index_patent_data(client, index_name, patent_data)
        print(f"Indexed {len(patent_data)} patents into '{index_name}' index.")
    
    except Exception as e:
        print(f"Error: {e}")