# Citation Verifier — Complete Beginner Guide

> Why we need it, how it works, and a line-by-line walkthrough of `verify_report_citations`.

---

## Table of contents

1. [Why we need this at all](#1-why-we-need-this-at-all)
2. [How it works in plain English](#2-how-it-works-in-plain-english)
3. [What an embedding actually is](#3-what-an-embedding-actually-is)
4. [The 4-step algorithm](#4-the-4-step-algorithm)
5. [Walkthrough with a concrete report](#5-walkthrough-with-a-concrete-report)
6. [The code, annotated line-by-line](#6-the-code-annotated-line-by-line)
7. [What the output looks like](#7-what-the-output-looks-like)
8. [TL;DR](#8-tldr)

---

## 1. Why we need this at all

### The problem: LLMs lie about sources

Your Synthesizer writes things like:

> "LangGraph runs 3x faster than LangChain in benchmarks **[4]**."

The `[4]` says: "Source #4 backs this claim — go check it if you want."

But here's the thing: **nobody has actually checked that source 4 says anything about speed.** The LLM might have:

- Stuck `[4]` there because it needed *some* citation
- Picked the closest-looking source from the list, even if it's about something else
- Cited a source that talks about LangGraph but never mentions benchmarks

This is called **citation hallucination**. Studies show LLMs do it **20–40% of the time**, even when they sound confident.

### The student-paper analogy

Imagine grading an essay:

```
Student writes:    "Vaccines are 95% effective [1]"
Source [1]:         A 2003 article about the history of vaccination
                    (no efficacy numbers anywhere in it)
```

The essay reads fine. The citation looks legit. But if you actually open source [1], you'd find it doesn't support the 95% claim at all. **The student bluffed.**

A teacher who actually reads each cited source catches the bluff. **The Citation Verifier is that teacher.**

### Why it's a big deal

Without verification:
- You ship a report claiming X is supported by 5 sources
- One of those citations is hallucinated
- Someone catches it → your credibility is gone

With verification:
- The report tells you upfront: "Citation [4] in section 'Performance' has similarity 0.42 — the source doesn't actually support this claim"
- You either remove the bad claim or replace the source
- **You ship work you can defend**

This is what makes your project stand out from "AI research tools" that just confidently lie.

---

## 2. How it works in plain English

The whole idea is one sentence:

> **Compare each `[N]` citation's surrounding sentence to the actual content of source N. If they're not similar in meaning, flag it.**

That's it.

The hard part is — how do you compare meaning? You can't just look for matching words. The sentence might say *"vaccines are highly effective"* and the source says *"immunization shows strong protective effects"* — same meaning, completely different words.

The trick: **embeddings**.

---

## 3. What an embedding actually is

An **embedding** is a list of numbers (typically 384 to 1536 numbers) that represents the *meaning* of a piece of text.

Two texts with similar meaning produce similar number lists, even if they use completely different words.

Example:

```
"Vaccines are highly effective"
    ↓ (the embedding model processes this)
[0.12, -0.83, 0.41, -0.05, ...]   ← 384 numbers


"Immunization shows strong protective effects"
    ↓
[0.14, -0.81, 0.43, -0.07, ...]   ← 384 numbers, very close to the first
```

The two number lists are **almost the same** — because the meaning is almost the same.

Now compare to:

```
"Vaccines are highly effective"
    ↓
[0.12, -0.83, 0.41, -0.05, ...]


"The Roman Empire fell in 476 AD"
    ↓
[-0.42, 0.55, -0.09, 0.71, ...]   ← totally different numbers
```

Different topic = different numbers.

### How we measure "how similar"

We use **cosine similarity** — a math operation that gives a number between 0 and 1:

| Similarity | Meaning |
|---|---|
| **1.0** | Identical meaning |
| **0.7+** | Strong similarity — citation supports the claim ✅ |
| **0.5–0.7** | Moderate — kinda related, suspicious |
| **<0.5** | Different topics — citation is probably hallucinated 🚩 |

We use **0.7 as our threshold**. Below that, we flag the citation as weak. Below 0.5, we flag it as **very weak** (probably hallucinated).

### Why we use sentence-transformers (local) instead of OpenAI's embedding API

| | sentence-transformers (local) | OpenAI API |
|---|---|---|
| Cost | $0 forever | ~$0.02 per million tokens |
| Speed | After first load: ~50–200/sec | Per-call network roundtrip |
| Dependency | Local model (~80MB once) | Requires Core42/OpenAI to support embeddings |
| Privacy | Stays on your machine | Sent to OpenAI |

For our use case (1500-character chunks, embedding similarity), **`all-MiniLM-L6-v2`** (384 dims, ~80MB) is plenty good. We don't need OpenAI's bigger models.

---

## 4. The 4-step algorithm

Here's what `verify_report_citations` does, broken into 4 steps:

```
                                                        ┌─────────────────────┐
                                                        │  FinalReport with   │
                                                        │  sections + sources │
                                                        └──────────┬──────────┘
                                                                   ↓
   STEP 1 — find every [N] in every section             ┌──────────┴──────────┐
   ─────────────────────────────────────                │  list of triples:   │
   Walk through report.sections; for each [N],          │  (cit_num,          │
   record (citation_num, surrounding_sentence,          │   sentence,         │
   section_heading)                                     │   section_heading)  │
                                                        └──────────┬──────────┘
                                                                   ↓
   STEP 2 — collect unique texts to embed               ┌──────────┴──────────┐
   ─────────────────────────────────────                │  unique sentences   │
   Each sentence + each cited source needs to be        │  + unique source    │
   embedded. Dedupe so the same text isn't embedded     │  texts (deduped)    │
   twice (saves time/RAM).                              └──────────┬──────────┘
                                                                   ↓
   STEP 3 — batch-embed all unique texts                ┌──────────┴──────────┐
   ─────────────────────────────────────                │  vector for every   │
   ONE call to sentence-transformers, in parallel.      │  unique text        │
   Way faster than embedding one at a time.             │  (list of floats)   │
                                                        └──────────┬──────────┘
                                                                   ↓
   STEP 4 — for each citation, compute similarity       ┌──────────┴──────────┐
   ─────────────────────────────────────                │  CitationWarning    │
   Look up the sentence's vector + the source's         │  for every citation │
   vector. Compute cosine similarity. If below 0.7,     │  with score < 0.7   │
   flag it as a warning.                                └─────────────────────┘
```

The key insight is **Step 2 (deduplication) + Step 3 (batching)** — we don't call the model 40 times for 20 citations. We call it ONCE with a list of all unique texts.

---

## 5. Walkthrough with a concrete report

Imagine the Synthesizer just produced this `FinalReport`:

### Sections (the report content)

```
Section 1 — "Architecture"
  Content:
  "LangGraph extends LangChain with graph-based execution [1, 2].
   It supports cycles natively [3]."

Section 2 — "Performance"
  Content:
  "Benchmarks show LangGraph runs 3x faster than LangChain [4]."
```

### Sources cited (the bibliography)

```
[1] Wikipedia article: "LangGraph (programming library)"
    snippet: "LangGraph is an extension of LangChain that adds a graph-based execution model..."

[2] Medium post: "Why graph architectures are powerful"
    snippet: "Graph-based systems allow for cycles, branching, and complex state management..."

[3] LangGraph docs: "Cycles in LangGraph"
    snippet: "LangGraph natively supports cycles in its execution graph, unlike linear chains..."

[4] Random cooking blog: "10 ways to cook chicken"  ← NOT about benchmarks!
    snippet: "Pan-fried chicken is a classic dish that requires high heat..."
```

The Synthesizer LLM hallucinated `[4]` — it cited a cooking blog because it ran out of relevant sources.

### Step 1 — find every citation

The function walks each section, finds `[N]` patterns, records:

```python
work = [
  (1, "LangGraph extends LangChain with graph-based execution [1, 2].", "Architecture"),
  (2, "LangGraph extends LangChain with graph-based execution [1, 2].", "Architecture"),  # same sentence, different cit
  (3, "It supports cycles natively [3].",                                  "Architecture"),
  (4, "Benchmarks show LangGraph runs 3x faster than LangChain [4].",     "Performance"),
]
```

**4 citation checks** to perform.

### Step 2 — collect unique texts to embed

For each citation we need to compare two texts: the **sentence** and the **source content**.

- Citation 1: sentence = "LangGraph extends..." | source = Wikipedia snippet
- Citation 2: **same sentence** | source = Medium post snippet
- Citation 3: sentence = "It supports cycles..." | source = LangGraph docs snippet
- Citation 4: sentence = "Benchmarks show..." | source = Cooking blog snippet

Now look — citation 1 and citation 2 share the SAME sentence. We don't want to embed it twice.

So we build a deduped pool of unique texts:

```python
unique_texts = [
  "LangGraph extends LangChain with graph-based execution [1, 2].",   # index 0
  "LangGraph is an extension of LangChain that adds a graph-based...", # index 1 (Wikipedia)
  "Graph-based systems allow for cycles, branching, ...",              # index 2 (Medium)
  "It supports cycles natively [3].",                                  # index 3
  "LangGraph natively supports cycles in its execution graph, ...",    # index 4 (Docs)
  "Benchmarks show LangGraph runs 3x faster than LangChain [4].",      # index 5
  "Pan-fried chicken is a classic dish that requires high heat...",   # index 6 (Cooking)
]
```

**7 unique texts** for **4 citation checks**. We saved one embedding call (the duplicate sentence).

For each citation we also remember WHICH unique-text index is the sentence and WHICH is the source:

```python
items_to_check = [
  (cit=1, sentence="LangGraph extends...", section="Architecture", sent_idx=0, src_idx=1),
  (cit=2, sentence="LangGraph extends...", section="Architecture", sent_idx=0, src_idx=2),
  (cit=3, sentence="It supports cycles...", section="Architecture", sent_idx=3, src_idx=4),
  (cit=4, sentence="Benchmarks show...",    section="Performance",  sent_idx=5, src_idx=6),
]
```

### Step 3 — batch-embed all 7 unique texts in ONE call

```python
embeddings = get_embeddings(unique_texts)
# Returns: [vec0, vec1, vec2, vec3, vec4, vec5, vec6]
# Each vec is a list of 384 floats
```

ONE call to sentence-transformers. ~100 milliseconds.

### Step 4 — compute similarity per citation

For each item, look up the sentence's vector and the source's vector, compute cosine similarity:

```
Citation 1: cosine_similarity(vec0, vec1) = 0.82  ✅ above 0.7 → no warning
Citation 2: cosine_similarity(vec0, vec2) = 0.71  ✅ above 0.7 → no warning
Citation 3: cosine_similarity(vec3, vec4) = 0.79  ✅ above 0.7 → no warning
Citation 4: cosine_similarity(vec5, vec6) = 0.18  🚩 below 0.5 → "very_weak" warning!
```

### Final output

```python
warnings = [
  CitationWarning(
    citation_number=4,
    section_heading="Performance",
    surrounding_text="Benchmarks show LangGraph runs 3x faster than LangChain [4].",
    cited_source_url="https://random-cooking-blog.com/...",
    cited_source_title="10 ways to cook chicken",
    similarity_score=0.18,
    severity="very_weak",
  )
]
```

The verifier **caught the hallucination**. The user reading the report sees:

> ⚠️ Citation [4] in section "Performance" has similarity 0.18 — the cited source doesn't appear to support this claim.

---

## 6. The code, annotated line-by-line

Now the same algorithm in code form. I'll annotate every line.

```python
def verify_report_citations(report: "FinalReport") -> list["CitationWarning"]:
    """Verify every citation in the report. Returns warnings for weak ones."""

    # Late import — CitationWarning is in synthesizer.py, which imports from
    # this file's module. Importing at function-call time avoids a circular import.
    from app.schemas.synthesizer import CitationWarning
```

This first part avoids a Python "circular import" — both files reference each other, so we delay the import until the function actually runs.

---

### Step 1 — find all citations across all sections

```python
    # work = list of (citation_num, sentence_containing_it, section_heading)
    work: list[tuple[int, str, str]] = []
    for section in report.sections:
        for num, sentence in _extract_citations_from_section(section.content):
            work.append((num, sentence, section.heading))

    if not work:
        logger.info("[citation_verifier] no citations found in report")
        return []
```

- We loop over every section in the report.
- For each section, we extract every `[N]` and the sentence it lives in (using the `_extract_citations_from_section` helper we walked through earlier).
- We attach the section's heading so the warning can tell the user "this happened in the 'Performance' section".
- If no citations exist → return empty list immediately. No work to do.

After this block, `work` looks like the example above:
```python
[(1, "LangGraph extends...", "Architecture"),
 (2, "LangGraph extends...", "Architecture"),
 (3, "It supports cycles...", "Architecture"),
 (4, "Benchmarks show...", "Performance")]
```

---

### Step 2 — build a deduped pool of unique texts

```python
    text_to_index: dict[str, int] = {}
    items_to_check: list[tuple[int, str, str, int, int]] = []
    # ↑ tuple = (citation_num, sentence, section_heading, sentence_idx, source_idx)
```

Two data structures:

- **`text_to_index`** — a dict mapping each unique text to its position in the embedding list. If we see the same sentence twice, we don't add it twice.
- **`items_to_check`** — for each citation, we record the citation number + sentence + section + the indexes where the sentence's text and the source's text live in the embedding list.

```python
    sources = report.sources_cited
    for num, sentence, heading in work:
        # Defensive: if the LLM cited [99] but only 5 sources exist, skip it
        if num < 1 or num > len(sources):
            logger.warning(
                f"[citation_verifier] citation [{num}] is out of range "
                f"(only {len(sources)} sources cited) — skipping"
            )
            continue

        source = sources[num - 1]                                 # Python is 0-indexed; [1] = sources[0]
        source_text = (source.full_content or source.snippet or source.title)[:SOURCE_TEXT_TRUNCATE]
        if not source_text.strip():
            continue                                              # No text to compare against — skip

        sentence_idx = text_to_index.setdefault(sentence,    len(text_to_index))
        source_idx   = text_to_index.setdefault(source_text, len(text_to_index))
        items_to_check.append((num, sentence, heading, sentence_idx, source_idx))
```

Walk through what's happening for citation 1:

1. `num=1`, sentence is `"LangGraph extends..."`, heading is `"Architecture"`
2. We look up `sources[0]` (the Wikipedia source — remember: `[1]` → index `0`)
3. `source_text` = the Wikipedia snippet (truncated to 1500 chars)
4. `text_to_index.setdefault(sentence, len(text_to_index))`:
   - `setdefault` is a Python idiom: "if the key exists, return its value; otherwise insert with the given default and return that"
   - First call: dict is empty, so `len(dict) = 0`. The sentence gets stored with index 0.
   - Returns 0 → `sentence_idx = 0`.
5. Same for source_text: dict now has 1 entry, so `len = 1`. The Wikipedia snippet gets stored with index 1. Returns 1 → `source_idx = 1`.
6. Append `(1, sentence, "Architecture", 0, 1)` to items_to_check.

For citation 2 (same sentence!):

7. `text_to_index.setdefault(sentence, ...)` — but the sentence is ALREADY in the dict at index 0. So `setdefault` returns 0 without inserting again. ✅
8. New source (Medium post) — gets a new index (2).
9. Append `(2, sentence, "Architecture", 0, 2)` — sentence_idx is the SAME (0).

This is the deduplication trick. **No matter how many citations a single sentence has, that sentence gets embedded exactly once.**

After the loop, `text_to_index` contains all 7 unique texts with positions 0..6 (matching our earlier example).

---

### Step 3 — embed everything in ONE batch

```python
    if not items_to_check:
        return []

    unique_texts = list(text_to_index.keys())
    logger.info(
        f"[citation_verifier] embedding {len(unique_texts)} unique texts "
        f"for {len(items_to_check)} citation checks"
    )
    embeddings = get_embeddings(unique_texts)
```

- `list(text_to_index.keys())` extracts the 7 unique texts in the order they were added (Python 3.7+ dicts preserve insertion order).
- `get_embeddings(unique_texts)` calls sentence-transformers ONCE with all 7 texts. Returns a list of 7 vectors, one per text, in the same order.
- After this line: `embeddings[0]` is the vector for the first unique text, `embeddings[1]` for the second, etc.

This is the biggest performance trick. If we embedded each citation's sentence-vs-source separately, we'd do 4 × 2 = 8 embedding calls. With dedup + batch we do 1 call covering all 7 unique texts. **8x reduction in work.**

---

### Step 4 — compute similarities and build warnings

```python
    warnings: list[CitationWarning] = []
    for num, sentence, heading, sent_idx, src_idx in items_to_check:
        sim = cosine_similarity(embeddings[sent_idx], embeddings[src_idx])

        if sim >= WEAK_THRESHOLD:
            continue                                           # citation looks fine, no warning

        severity = "very_weak" if sim < VERY_WEAK_THRESHOLD else "weak"
        source = report.sources_cited[num - 1]

        warnings.append(CitationWarning(
            citation_number=num,
            section_heading=heading,
            surrounding_text=sentence,
            cited_source_url=str(source.url),
            cited_source_title=source.title,
            similarity_score=round(sim, 3),
            severity=severity,
        ))

    logger.info(
        f"[citation_verifier] {len(warnings)} warnings flagged "
        f"out of {len(items_to_check)} citations"
    )
    return warnings
```

For each citation we recorded:

1. Look up the **sentence's vector** at `embeddings[sent_idx]`.
2. Look up the **source's vector** at `embeddings[src_idx]`.
3. Compute cosine similarity (a single float between 0 and 1).
4. **If similarity >= 0.7** (`WEAK_THRESHOLD`): citation is fine, skip.
5. **Else**: build a `CitationWarning`:
   - `severity = "very_weak"` if similarity < 0.5, else `"weak"`
   - Capture the citation number, section, sentence, source URL+title, score, severity
6. Add to `warnings` list.

Return all the warnings.

---

## 7. What the output looks like

After running, `final_report.citation_warnings` will be a list (possibly empty):

```json
"citation_warnings": [
  {
    "citation_number": 4,
    "section_heading": "Performance",
    "surrounding_text": "Benchmarks show LangGraph runs 3x faster than LangChain [4].",
    "cited_source_url": "https://random-cooking-blog.com/post-x",
    "cited_source_title": "10 ways to cook chicken",
    "similarity_score": 0.18,
    "severity": "very_weak"
  }
]
```

Empty list = no problems detected. Non-empty = citation hallucinations caught.

---

## 8. TL;DR

The `verify_report_citations` function does this:

1. **Find** every `[N]` in every section, paired with its surrounding sentence and section heading.
2. **Dedupe** — the same sentence may have multiple citations; the same source may be cited multiple times. We collect each unique text only once.
3. **Embed** all unique texts in ONE batch call to a local sentence-transformers model. This converts each text into a 384-number vector representing meaning.
4. **Compare** — for each citation, compute cosine similarity between the surrounding sentence's vector and the cited source's vector. Score in [0, 1].
5. **Flag** — if similarity < 0.7, create a `CitationWarning`. If < 0.5, mark it `very_weak` (probably hallucinated).

The whole thing is fast (~100ms for a typical report), free (local model, no API), and catches the hallucinations that other AI research tools silently ship.

---

## Why this matters one more time

Most AI research tools today hallucinate citations and ship the result with confidence. By doing this verification step, your project produces output that **acknowledges its own uncertainty** — the gold standard for trustworthy AI research.

When you describe this in an interview or on a resume:

> "My system catches citation hallucinations using local embedding similarity. The Synthesizer cites a source, the Verifier checks if the source actually supports the surrounding claim. Below 0.7 cosine similarity, we flag it. Below 0.5, we mark it as likely hallucinated."

That's a senior-engineer answer.
