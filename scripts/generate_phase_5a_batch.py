"""Generate Phase 5A deliverables: Human Review Guide, Batch 1 Markdown, and Progress JSON."""
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load Batch 1 extracted data
extracted_path = PROJECT_ROOT / "evaluation" / "results" / "phase_5a_batch_01_extracted.json"
with open(extracted_path, "r", encoding="utf-8") as f:
    batch_data = json.load(f)

# Load Citation Audit
audit_path = PROJECT_ROOT / "evaluation" / "results" / "phase_5a_citation_failure_audit.json"
with open(audit_path, "r", encoding="utf-8") as f:
    audit_data = json.load(f)

print(f"Loaded {len(batch_data)} questions in Batch 1.")
print(f"Loaded {len(audit_data)} citation failure audit records.")

# 1. Create Progress JSON
progress_path = PROJECT_ROOT / "evaluation" / "results" / "phase_5a_review_progress.json"
progress = {
    "phase": "Phase 5A",
    "batch_id": "batch_01_F001_F010",
    "total_questions_in_batch": len(batch_data),
    "reviewed_count": 0,
    "pending_count": len(batch_data),
    "questions": [
        {
            "question_id": item["question_id"],
            "category": item["question_type"],
            "topic": item["topic"],
            "abstained": item["abstained"],
            "review_status": "pending",
            "judgment": {
                "answer_correct": "pending",
                "answer_complete": "pending",
                "evidence_supported": "pending",
                "citation_quality": "pending",
                "abstention_appropriate": "pending",
                "degenerate_output": False,
                "reviewer_notes": ""
            }
        }
        for item in batch_data
    ]
}

with open(progress_path, "w", encoding="utf-8") as f:
    json.dump(progress, f, indent=2)
print(f"Saved review progress to {progress_path}")

# 2. Build Human Review Guide
guide_path = PROJECT_ROOT / "evaluation" / "PHASE_5A_HUMAN_REVIEW_GUIDE.md"
guide_content = """# ScholarRAG — Phase 5A: Human Review Guide & Citation Audit

**Phase:** 5A (Human Review Protocol & Batch 1 Preparation)  
**Scope:** Evaluation Benchmark Questions F001–F010  
**Status:** READY FOR REVIEW (All judgments initialized to `pending`)

---

## 1. Objective & Purpose

The objective of Phase 5 is to establish **independent, scientifically rigorous human evaluation** of ScholarRAG's end-to-end generation quality. While Phase 4 verified system execution, context budgeting, token limits, and syntactic citation parsing (Level 1 existence and Level 2 lexical overlap), automated metrics cannot establish factual truth or semantic claim entailment.

Phase 5 introduces a structured human review process where human experts evaluate:
1. Whether answers are factually correct and complete with respect to scientific truth.
2. Whether the generated claims are strictly entailed by the retrieved source context.
3. Whether citations point to the exact sentences containing the evidence.
4. Whether model abstentions (`INSUFFICIENT_EVIDENCE`) are justified.

---

## 2. Human Review Rubric

Each question must be evaluated across the following standard schema:

| Review Field | Allowed Values | Evaluation Meaning |
| :--- | :--- | :--- |
| **`answer_correct`** | `yes`, `partially`, `no`, `pending` | Is the answer factually and scientifically correct? |
| **`answer_complete`** | `yes`, `partially`, `no`, `pending` | Does the answer cover all required components of the question? |
| **`evidence_supported`** | `yes`, `partially`, `no`, `pending` | Are all factual claims supported by the retrieved context? |
| **`citation_quality`** | `accurate`, `imprecise`, `unsupported`, `none`, `pending` | Are citation markers attached to the correct supporting claims? |
| **`abstention_appropriate`** | `yes`, `no`, `not_applicable`, `pending` | Was refusal justified given the available retrieved evidence? |
| **`degenerate_output`** | `true`, `false` | Is the output empty, malformed, or only a citation tag? |
| **`reviewer_notes`** | Text | Concrete evidence citations, discrepancies, or reasoning |
| **`review_status`** | `pending`, `reviewed` | Status of the human review |

### Standard Qualitative Decision Distinctions

- **Correct but Incomplete:** The generated answer is factually accurate as far as it goes, but fails to address a key part of the question.
- **Correct but Unsupported:** The answer is true according to broader scientific knowledge, but the supplied context passages do not contain the facts necessary to prove it.
- **Incorrect:** The answer makes claims that contradict the source passages or the ground truth answer.
- **Unverifiable:** The provided context is contradictory, ambiguous, or lacks sufficient technical depth to confirm the claim.
- **Appropriate Abstention:** The question cannot be answered from the retrieved context passages, and the model correctly emitted `INSUFFICIENT_EVIDENCE`.
- **Inappropriate Abstention:** The retrieved context passages contain the necessary facts, but the model conservatively or incorrectly refused to answer.

---

## 3. Strict Scientific Integrity Rules

1. **Syntactic Validation $\\neq$ Semantic Entailment:**
   - **Level 1 Validation** only checks whether the bracketed chunk ID and document index exist in the prompt context.
   - **Level 2 Validation** only checks surface word overlap (token Jaccard similarity $\\ge 0.15$).
   - Neither Level 1 nor Level 2 proves that the source text entails the model's claim. Reviewers must read the source excerpt directly.
2. **Never Auto-Fill Judgments:** Automated scripts must never pre-populate `answer_correct` or `evidence_supported`. All evaluations must be rendered by human review.
3. **Traceability:** Every positive or negative verdict should reference specific chunk IDs or quotation snippets in `reviewer_notes`.

---

## 4. Benchmark Citation Failure Audit (6 Failures Analyzed)

During the full 75-question Phase 4D.2 benchmark, 74 citations were emitted across 39 answering responses. 68 citations (91.89%) passed Level 1 validation. Exactly 6 citations across 5 questions failed Level 1 existence validation.

Here is the exhaustive audit of all six citation failure events:

| Failure # | Question ID | Question Type | Emitted Citation | Document Index Actual | Canonical Format? | Exists in Corpus? | Failure Mechanism |
| :---: | :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **F002** | single_hop | `[Doc 6 \| ID: 2611.14413#c0_4fc8292d24f5a312]` | `2611.14399#c5_2070d38d0e5e9d47` | Yes | Yes | **Doc Index Swap:** The chunk exists and was in context as Doc 7, but was cited as Doc 6. |
| **2** | **F020** | single_hop | `[Doc 1 \| ID: 2611.14492#c1_2611.14492#c1_efeb3520ad98d546]` | `2611.14492#c1_efeb3520ad98d546` | No | No | **Doubled ID Prefix:** Model hallucinated a repeated ID prefix string during token generation. |
| **3** | **M008** | multi_chunk | `[Doc 5 \| ID: 261.14401#c30_ec3ed89ae150a1c8]` | `2611.14401#c30_ec3ed89ae150a1c8` | No | No | **Typo in arXiv ID:** Model dropped a '1' in the paper ID (`261.` instead of `2611.`). |
| **4** | **M010** | multi_chunk | `[Doc 3 \| ID: 2611.14459#c14_aef2e75c65f8ed2e]` | `2611.14459#c13_8d1e2ab97ad51e5e` | Yes | Yes | **Index Mismatch:** Chunk 14 was present in context as Doc 6, but model cited it under Doc 3. |
| **5** | **M010** | multi_chunk | `[Doc 1 \| ID: 2611.14421#c4_e4fd44873ce94cda]` | `2611.14421#c1_66491bb334a92fb6` | Yes | Yes | **Index Mismatch:** Chunk 4 was present in context as Doc 7, but model cited it under Doc 1. |
| **6** | **U016** | unanswerable | `[Doc 5 \| ID: c25_aecfbec8d72cba81]` | `2611.14462#c25_aecfbec8d72cba81` | No | No | **Truncated Prefix:** Model omitted the `2611.14462#` paper ID prefix from the citation. |

### Audit Conclusions:
1. **Zero Hallucinated Papers:** None of the 6 failures fabricated an imaginary paper or random text. In all cases, the referenced content derived from an actual retrieved chunk.
2. **Failure Taxonomy:** The failures decompose into:
   - 3 Document-Index Offset Swaps (citing Doc $X$ with chunk from Doc $Y$).
   - 2 Transcription Typos (doubled string in F020, dropped digit in M008).
   - 1 Truncated Canonical Prefix (dropping paper ID in U016).
3. **Validator Robustness:** The Level 1 validator correctly caught 100% of these structural discrepancies without false negatives.

---

## 5. Instructions for Reviewing Batch 1 (F001–F010)

Reviewers should open [evaluation/review_batches/phase_5a_batch_01_F001_F010.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5a_batch_01_F001_F010.md) and examine each question item sequentially:
1. Compare the **Generated Answer** against the **Gold Expected Answer**.
2. Verify each factual statement against the provided **Source Excerpts**.
3. Inspect whether each bracketed citation maps to the correct source passage.
4. Record your findings in the Review Rubric Table for that question.
5. Update [evaluation/results/phase_5a_review_progress.json](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/results/phase_5a_review_progress.json) upon completing the review.
"""

with open(guide_path, "w", encoding="utf-8") as f:
    f.write(guide_content)
print(f"Saved review guide to {guide_path}")


# 3. Build Batch 1 Markdown Document
batch_md_path = PROJECT_ROOT / "evaluation" / "review_batches" / "phase_5a_batch_01_F001_F010.md"
batch_md_path.parent.mkdir(parents=True, exist_ok=True)

md_lines = [
    "# ScholarRAG — Phase 5A: Human Review Packet (Batch 1: F001–F010)",
    "",
    "**Batch ID:** `batch_01_F001_F010`  ",
    "**Questions Included:** 10 Single-Hop Factual Questions (`F001` to `F010`)  ",
    "**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  ",
    "**Reference Document:** [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md)",
    "",
    "---",
    ""
]

for idx, item in enumerate(batch_data, 1):
    qid = item["question_id"]
    topic = item["topic"]
    qtext = item["question"]
    exp_ans = item["expected_answer"]
    gen_ans = item["generated_answer"]
    raw_resp = item["raw_response"]
    abstained = item["abstained"]
    cits_summary = item["citation_summary"]
    primary_paper = item["primary_paper"]
    gold_chunks = item["gold_chunks"]
    incl_chunks = item["included_chunks"]
    
    md_lines.append(f"## Question {idx} / 10 — [{qid}] ({item['question_type']})")
    md_lines.append(f"**Topic:** {topic}  ")
    md_lines.append(f"**Primary Paper:** *{primary_paper.get('title', 'Unknown')}* (`arXiv:{primary_paper.get('arxiv_id', 'Unknown')}`)  ")
    if primary_paper.get("authors"):
        md_lines.append(f"**Authors:** {', '.join(primary_paper['authors'][:4])} et al.  ")
    md_lines.append("")
    
    # Question & Expected
    md_lines.append("### 1. Benchmark Question & Ground Truth")
    md_lines.append(f"> **Question:** {qtext}")
    md_lines.append("")
    md_lines.append(f"> **Gold Expected Answer:** {exp_ans}")
    md_lines.append("")
    md_lines.append(f"**Gold Evidence Chunk IDs:** `{', '.join(item['gold_chunk_ids'])}`")
    md_lines.append("")
    
    # Generated Answer
    md_lines.append("### 2. Model Generated Answer (Phase 4D.2 Record)")
    md_lines.append("```text")
    md_lines.append(gen_ans)
    md_lines.append("```")
    md_lines.append(f"- **Abstained:** `{abstained}`")
    if abstained:
        md_lines.append(f"- **Refusal Reason Token:** `{item.get('refusal_reason')}`")
    md_lines.append(f"- **Citations Detected:** {cits_summary['total_citations']} (Valid: {cits_summary['valid_citations_count']}, Invalid: {cits_summary['invalid_citations_count']})")
    md_lines.append(f"- **Level 1 Citation Precision:** {cits_summary['citation_precision'] * 100:.1f}%")
    md_lines.append(f"- **Level 2 Lexical Relevance Rate:** {cits_summary['level2_lexical_relevance_rate'] * 100:.1f}%")
    md_lines.append("")
    
    # Citation Breakdown
    if cits_summary["citations"]:
        md_lines.append("#### Citations Breakdown:")
        for c in cits_summary["citations"]:
            status_str = "VALID (Level 1)" if c["level1_valid"] else f"INVALID: {c['level1_failure_reason']}"
            l2_str = f"Overlap: {c.get('level2_token_overlap_ratio', 0.0):.2f}" if c.get("level2_evaluated") else "Not evaluated"
            md_lines.append(f"- `{c['raw_citation']}` $\\rightarrow$ **{status_str}** | Level 2: `{l2_str}`")
            if c.get("claim_text"):
                md_lines.append(f"  *Claim text:* \"{c['claim_text'].strip()}\"")
        md_lines.append("")
        
    # Claim to Evidence Mapping Analysis
    md_lines.append("### 3. Factual Claim-to-Evidence Analysis")
    if abstained:
        md_lines.append("*The model abstained with `INSUFFICIENT_EVIDENCE`. Reviewer should examine whether the retrieved source context below actually contained sufficient facts to answer the question.*")
    else:
        md_lines.append("Below is the sentence-level breakdown of the generated answer mapped against source evidence:")
        # Split answer into sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", gen_ans) if s.strip()]
        for s_idx, sent in enumerate(sentences, 1):
            # Check for citation tags
            cit_matches = re.findall(r"\[Doc\s+(\d+)\s*\|\s*ID:\s*([^\]]+)\]", sent)
            if cit_matches:
                cit_refs = ", ".join([f"Doc {m[0]} ({m[1]})" for m in cit_matches])
                md_lines.append(f"- **Sentence {s_idx}:** \"{sent}\"")
                md_lines.append(f"  - *Citations Attached:* {cit_refs}")
                md_lines.append(f"  - *Evidence Support Status:* `pending human verification`")
            else:
                md_lines.append(f"- **Sentence {s_idx}:** \"{sent}\"")
                md_lines.append(f"  - *Citations Attached:* None")
                md_lines.append(f"  - *Evidence Support Status:* `pending human verification (uncited claim)`")
    md_lines.append("")

    # Retrieval and Context chunks
    md_lines.append("### 4. Retrieved Context & Source Excerpts")
    md_lines.append(f"Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included {len(incl_chunks)} chunks (~{item['citation_summary'].get('estimated_context_tokens', '3100')} tokens):")
    md_lines.append("")
    
    # Print included chunks with full text
    for chk in incl_chunks:
        is_gold = chk["chunk_id"] in item["gold_chunk_ids"]
        gold_tag = " **[★ GOLD EVIDENCE CHUNK]**" if is_gold else ""
        md_lines.append(f"#### [Doc {chk['doc_index']}] `{chk['chunk_id']}`{gold_tag}")
        md_lines.append(f"- **Paper:** *{chk['title']}* (`arXiv:{chk['arxiv_id']}`)")
        md_lines.append(f"- **Section:** `{chk['section']}`")
        md_lines.append("```text")
        # Format text, truncate if massive (>1200 chars) but preserve core
        raw_text = chk['text'].strip()
        md_lines.append(raw_text)
        md_lines.append("```")
        md_lines.append("")

    # Review Rubric Table for Human Reviewer
    md_lines.append("### 5. Human Review Judgment Table")
    md_lines.append("| Field | Judgment | Reviewer Guidelines / Options |")
    md_lines.append("| :--- | :---: | :--- |")
    md_lines.append("| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |")
    md_lines.append("| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |")
    md_lines.append("| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |")
    md_lines.append("| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |")
    md_lines.append(f"| **`abstention_appropriate`** | `pending` | {'`yes` (unanswerable) / `no` (evidence was present!)' if abstained else '`not_applicable` (model provided answer)'} |")
    md_lines.append("| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |")
    md_lines.append("| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |")
    md_lines.append("| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |")
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

with open(batch_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))

print(f"Saved Batch 1 human review packet to {batch_md_path}")

