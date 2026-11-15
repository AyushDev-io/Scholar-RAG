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

papers = ["2611.14401", "2611.14462", "2611.14491", "2611.14480", "2611.14432", "2611.14467", "2611.14516"]

for pid in papers:
    print(f"\n================ Paper {pid} ================")
    p_chunks = [p for p in payloads if p["arxiv_id"] == pid]
    for c in p_chunks[:5]:
        txt_snippet = c["text"][:150].replace("\n", " ")
        print(f"ID: {c['chunk_id']} | Sec: {c.get('section')} | ChkIdx: {c.get('chunk_index')}")
        print(f"     Text: {txt_snippet}")

