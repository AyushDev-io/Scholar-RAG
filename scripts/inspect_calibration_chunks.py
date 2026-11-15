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

payloads = {p.payload["chunk_id"]: p.payload for p in all_points}

# Helper to inspect chunk
def inspect_chunk(cid):
    if cid in frozen_chunk_ids:
        print(f"WARNING: {cid} IS IN FROZEN BENCHMARK GOLD CHUNKS!")
    c = payloads.get(cid)
    if not c:
        print(f"ERROR: {cid} not found in Qdrant!")
        return None
    print(f"[{cid}] ({c['arxiv_id']} - {c.get('section')})")
    print(c.get("text", "")[:300].replace("\n", " "))
    print()
    return c

# Let's inspect candidate chunks for our questions:
candidates = [
    # 2611.14401 (Monsoon)
    "2611.14401#c2_125d08f7aa9e3f71", # Abstract / overview
    "2611.14401#c6_98666597214d3709", # Equation 1 / BL definition
    "2611.14401#c12_6b47c0c1b0ce4e0c", # Neural network kernel
    # 2611.14462 (TabPFN energetic materials)
    "2611.14462#c33_af07b886aca7d5b9", # 3 properties: impact sensitivity, decomposition temp, crystal density
    "2611.14462#c4_9a87d0c7f7639d1b",
    # 2611.14480 (Pterodactyl)
    "2611.14480#c2_e430c6a512c40c88",
    "2611.14480#c5_895427ecff8f1a23",
    # 2611.14491 (TimeSeek)
    "2611.14491#c2_2c7ac53f1904097e",
    "2611.14491#c5_bb9412ec7824128f",
    # 2611.14432 (BEHAVIOR Challenge)
    "2611.14432#c2_2d4d8c6b7381615c",
    "2611.14432#c4_44525d6f14065d64",
    # 2611.14516 (TorchCurves)
    "2611.14516#c2_eb8f9ae81c6a3795",
    "2611.14516#c4_71d7981ad66db213",
    # 2611.14467 (Coverage Collapse)
    "2611.14467#c2_4492da53c0cb9bf0",
    "2611.14467#c6_1b44c68885eb7042"
]

print("Inspecting selected candidate chunks:")
for cid in candidates:
    inspect_chunk(cid)

