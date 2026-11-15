import json

with open("data/metadata/papers_metadata.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        print(f"{p['arxiv_id']}: {p['title']}")

