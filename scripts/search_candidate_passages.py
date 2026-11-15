import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.vector_store import QdrantVectorStore

with open("evaluation/dataset/scholarrag_eval_v1.json", "r", encoding="utf-8") as f:
    bench = json.load(f)

frozen_chunk_ids = set()
for q in bench["questions"]:
    for cid in q.get("relevant_chunk_ids", []):
        frozen_chunk_ids.add(cid)

vs = QdrantVectorStore()
client = vs.client
col = vs.collection_name

all_points = []
offset = None
while True:
    res, offset = client.scroll(collection_name=col, limit=500, offset=offset, with_payload=True, with_vectors=False)
    all_points.extend(res)
    if offset is None or not res:
        break

payloads = [p.payload for p in all_points if p.payload["chunk_id"] not in frozen_chunk_ids and p.payload.get("section") != "References"]

def search_text(keywords, limit=5):
    matches = []
    for p in payloads:
        txt = p.get("text", "").lower()
        if all(kw.lower() in txt for kw in keywords):
            matches.append(p)
    return matches[:limit]

# Let's inspect some candidate chunks for technical topics:
queries = [
    ["monsoon", "symbolic regression", "buoyancy"],
    ["era5", "precipitation", "constraint"],
    ["kan", "spline", "activation"],
    ["speculative decoding", "draft", "acceptance"],
    ["lora", "rank", "adapter"],
    ["time series", "foundation model", "patch"],
    ["audio", "spectrogram", "sample rate"],
    ["tabular", "tree", "xgboost"]
]

for q in queries:
    print(f"\n=== Search: {q} ===")
    res = search_text(q, limit=2)
    for r in res:
        print(f"[{r['chunk_id']}] ({r['arxiv_id']} - {r['section']})")
        print(r['text'][:200].replace("\n", " "))
