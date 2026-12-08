import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.vector_store import get_vector_store

vs = get_vector_store()

with open('evaluation/results/phase_4d2_generation_results.jsonl', 'r', encoding='utf-8') as f:
    recs = [json.loads(line) for line in f]

invalid_recs = [r for r in recs if r['citation_summary']['invalid_citations_count'] > 0]

print(f'Total records with invalid citations: {len(invalid_recs)}')

for r in invalid_recs:
    qid = r['question_id']
    qtype = r['question_type']
    budget = r['context_budget']
    incl_ids = budget.get('included_chunk_ids', [])
    ret_ids = r.get('retrieved_chunk_ids', [])
    cits = r['citation_summary']['citations']
    
    print(f'\n================== {qid} ({qtype}) ==================')
    print('Included context chunk IDs (by Doc index 1..N):')
    for idx, cid in enumerate(incl_ids, 1):
        print(f'  [Doc {idx}]: {cid}')
        
    for c in cits:
        if not c['level1_valid']:
            raw = c['raw_citation']
            doc_idx = c['doc_index']
            cid = c['chunk_id']
            reason = c['level1_failure_reason']
            print(f'\n  FAILED CITATION: {raw}')
            print(f'    Parsed Doc Index: {doc_idx}')
            print(f'    Parsed Chunk ID:  {cid}')
            print(f'    Validator Reason: {reason}')
            
            # Check 1: Does chunk exist in Qdrant?
            pt = vs.get_by_chunk_id(cid) if cid else None
            exists_in_corpus = pt is not None
            print(f'    References existing chunk in corpus: {exists_in_corpus}')
            
            # Check 2: Correct document index?
            if doc_idx and 1 <= doc_idx <= len(incl_ids):
                actual_at_doc = incl_ids[doc_idx - 1]
                correct_doc_idx = (actual_at_doc == cid)
                print(f'    Doc {doc_idx} actual chunk ID: {actual_at_doc}')
                print(f'    Uses correct doc index: {correct_doc_idx}')
            else:
                print(f'    Doc index {doc_idx} out of range [1..{len(incl_ids)}]')
                correct_doc_idx = False
                
            # Check 3: Matches canonical format?
            is_canonical = bool(re.match(r'^\d{4}\.\d{4,5}(?:v\d+)?#c\d+_[a-f0-9]+$', cid)) if cid else False
            print(f'    Matches canonical chunk ID: {is_canonical}')
            
            # Check 4: Included in generation context?
            in_ctx = cid in incl_ids
            in_ret = cid in ret_ids
            print(f'    References chunk actually included in context: {in_ctx} (in retrieved: {in_ret})')
            
            # Check 5: Level 1 and Level 2 validation
            print(f'    Passes Level 1 validation: {c["level1_valid"]}')
            print(f'    Passes Level 2 validation: {c.get("level2_lexically_relevant", False)}')
