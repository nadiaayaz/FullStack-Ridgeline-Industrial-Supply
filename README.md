# Ridgeline Quote Desk

Ridgeline Industrial Supply (fictional) is a US distributor of industrial parts: about $800M in annual revenue, 40,000 products, 3 warehouses. About 400 requests for quotes (RFQs) arrive each week by email, as email text, PDFs, Excel files, and sometimes photos.

## Repository

https://github.com/nadiaayaz/FullStack-Ridgeline-Industrial-Supply

## How to Run

### Setup

Tested with Python 3.14. The code avoids 3.12+ only syntax.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # optional: put an OpenAI or Anthropic key in LLM_API_KEY
```

The pipeline runs fully without a key. The key enables two things: the LLM fallback for ambiguous descriptions, and opt-in OCR of photos. Settings, read from the environment or `.env`:

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | `sk-ant-...` selects Claude; any other key selects OpenAI |
| `LLM_PROVIDER` | force `openai`, `anthropic` or `bedrock` |
| `LLM_MODEL` | override the pinned model (default OpenAI `gpt-4.1-2025-04-14`) |
| `LLM_REGION` | AWS region, Bedrock only |
| `LLM_CACHE` | answer cache file (default `.cache/llm_choices.json`); `off` disables it |

### Pipeline

```bash
.venv/bin/python -m quote_desk.pipeline                      # all six RFQs -> outputs/<rfq_id>.json
.venv/bin/python -m quote_desk.pipeline ridgeline-quote-desk-data-pack/rfqs/rfq_02_clearwater.pdf
.venv/bin/python -m quote_desk.pipeline --no-llm             # deterministic only
.venv/bin/python -m quote_desk.pipeline --extract-only FILE  # print extracted lines, no matching
.venv/bin/python -m quote_desk.pipeline --ocr                # transcribe the photo instead of stubbing it (needs an OpenAI key)
```

Options: `--out DIR` (default `outputs/`) and `--data DIR` (default `ridgeline-quote-desk-data-pack/`). Each run prints one summary row per RFQ: customer, number of lines, how many matched and how many need review.

### Evaluation

```bash
.venv/bin/python -m evaluation.evaluate           # scores rfq_01-03, writes evaluation/results.json
.venv/bin/python -m evaluation.evaluate --no-llm
```

The evaluator runs the pipeline once for each candidate review threshold (0.70, 0.80, 0.90) and prints a comparison table. It selects a threshold and writes every metric to `evaluation/results.json`. It exits non-zero when no threshold reaches 100% precision.

### Tests and submission check

```bash
.venv/bin/python -m unittest discover -s tests -t .   # 95 tests
.venv/bin/python check_submission.py
```

## Approach

### Shape of the pipeline

```
file -> extraction (per format) -> customer resolution -> matching (per line) -> outputs/<rfq_id>.json
```

| Module | Responsibility |
|---|---|
| `quote_desk/extraction.py` | one reader per format, all returning the same `ExtractedLine` structure |
| `quote_desk/lineparse.py`, `emails.py` | free-text line parsing; splitting forwarded chains and applying amendments |
| `quote_desk/units.py` | unit normalisation, only where a mapping is certain |
| `quote_desk/customers.py` | customer resolution from company names and email domains |
| `quote_desk/matcher.py` | product matching, confidence, flags and the review decision |
| `quote_desk/llm.py` | optional, constrained LLM fallback and opt-in photo transcription |
| `quote_desk/pipeline.py` | orchestration and CLI; the same code path for all six RFQs |
| `evaluation/evaluate.py` | the only code that reads `answer_key/` (a test enforces this) |

### Extraction

- **Email text (rfq_01):** parses item lines with a deterministic grammar, e.g. `20 ea 6204-2RS bearings`, `RL159429 x 3`, `..., 2 boxes`, `- qty 2`. It strips signatures and greetings.
- **PDF (rfq_02):** `pdfplumber` reads the table, using its separate part-number and description columns. Header and footer text (ship-to, terms) goes to `non_item_rows`.
- **Excel (rfq_03):** `openpyxl` locates the columns by header name. Rows that aren't items, such as the delivery note, go to `non_item_rows`. "same as above but 1/2\"" is resolved against the previous line by swapping one spec.
- **Photo (rfq_04):** produces a stub line: flag `stub`, `needs_review: true`, and a note that proper processing needs OCR. `--ocr` sends the image to a vision model, but that output is not validated well enough to be the default.
- **Forwarded chain (rfq_05):** splits the chain into messages and uses only the latest instructions. "make the motor 5HP not 3" rewrites the spec and "gaskets qty 40" changes the quantity. The grease line, which wasn't amended, stays as originally requested. Amended lines carry an `amended` flag and a note giving the original request.
- **Messy email (rfq_06):** extracts only what is stated:
  - **Vague quantities** ("a few boxes") give quantity `null` with `quantity_unclear`.
  - **Missing quantities** give `quantity_missing`.
  - **Open substitutions** ("whatever you have thats equivalent") give `ambiguous_substitution`.
  - **Bare quantities** for boxed products ("300 bolts" when bolts are sold per box) give unit `null` with `unit_unclear`. We don't guess whether 300 means pieces or boxes.

**Units:**
- Only mappings we're certain of are normalised: `ea→EA`, `box→BX`, `case→CS`, `pair→PR`, and so on. Anything else is kept as written and flagged.
- A pail of 5-gallon oil maps to `EA` only because the catalogue sells that product as one 5-gallon pail per EA. Tri-County's 6 pails stay quantity 6.

### Customer resolution

Customers are resolved deterministically from the sender's email domain and from company names in the text:
- A domain matches when its label is spelled from the customer's name words (`mesafab` → Mesa Fabrication).
- In the text, it looks for full names, leading partial names and initials.
- Ridgeline's own domains and free-mail domains are ignored.
- Conflicting evidence adds `customer_conflict`; no evidence adds `customer_not_found`.

### Matching: priority order

Every line goes through the same priority order. The first step that produces a reliable answer wins:

| # | Step | Base confidence |
|---|---|---|
| 1 | Exact Ridgeline part number (`RL######`) found in the catalogue | 0.99 |
| 2 | Exact competitor part number in `cross_reference.csv` | 0.95; lower if the reference is ambiguous (0.85), contradicts the description (0.60) or has no verification date (−0.03) |
| 3 | Discontinued product → follow `replaced_by` to the active successor, adding the `discontinued_replaced` flag | −0.05 from the step that found it |
| 4 | Description match: domain-aware tokens (thread specs, fractions, `150#`→150lb, synonyms such as bolt/screw and hyd/hydraulic), IDF-weighted scoring, a penalty for each missing size or grade token, and a unit tie-break | `min(0.95, score × (0.65 + 0.35 × margin/0.25))` |
| 5 | Optional LLM: chooses among the top 5 retrieved candidates only. The response is a strict JSON schema enum of those part numbers or `NONE`; pinned model, temperature 0, fixed seed, cached | capped at 0.70, so always reviewed |
| 6 | Abstain | 0.00 |

Every output line carries:
- `confidence`
- `match_method`, one of `ridgeline_part_number`, `cross_reference`, `description` or `llm`
- `needs_review`
- `flags`
- a `note` with the evidence

Discontinued products are folded into their successor before ranking, so a discontinued item and its replacement never tie against each other.

### Abstention

The matcher returns no part number rather than guessing. It abstains when:
- no catalogue product reaches the plausibility score of 0.30 (`not_carried`, as for forklift tyres)
- several products fit about equally well (lead < 0.10) and neither the unit nor the LLM separates them (`needs_human_review`)
- the line refers to a previous order that isn't in the data
- the line is a competitor part that isn't in the cross-reference and has no usable description. rfq_06 line 3 is an example: `NF-778812`, "whatever you have thats equivalent".

An abstention always has `confidence: 0.0`, `match_method: null`, `needs_review: true` and a flag saying why. One function, `Matcher._finish`, sets these values. It also applies the review rule:
- **Low confidence:** confidence < `review_threshold` (0.90) adds `low_confidence`.
- **Review flags:** any flag such as `close_substitute`, `pack_quantity_differs`, `unit_mismatch`, `cross_reference_conflict` or `quantity_unclear` forces review.

## Evaluation

The answer keys cover rfq_01–03: 19 lines, 17 with an expected part and 2 expected abstentions. `evaluation/evaluate.py` lines up predictions with the key by line number. It re-runs the real pipeline for each threshold, so no numbers are simulated or hard-coded. A match counts as **auto-accepted** when it has a part number and `needs_review` is false.

### Results at the selected threshold (0.90)

| Metric | Value | Definition |
|---|---|---|
| Extraction accuracy | **1.000** | lines with correct quantity and unit / (expected lines + spurious lines) |
| Matching precision | **1.000** | correct auto-accepted parts / auto-accepted parts (14/14) |
| Matching recall | **0.824** | correct auto-accepted parts / lines with an expected part (14/17) |
| Customer ID accuracy | **1.000** | 3/3 RFQs |
| Abstention accuracy | **1.000** | lines where "predicted null" agrees with "expected null" (19/19) |
| False match rate | **0.000** | lines given a wrong part, reviewed or not (0/19) |
| Lines sent for human review | **26.3%** | 5/19: the 2 correct abstentions and 3 correct description matches scoring 0.82–0.88 |

**Other measured results:**
- Every suggested part is correct, including those sent to review. Suggestion precision and recall are both 1.0.
- Match method agrees with the key on every line.
- Non-item rows for rfq_03 are correct.
- Flags match the key exactly on 16 of 19 lines; every expected flag is present. The 3 differences are extra flags we add on purpose: `low_confidence` on the three reviewed description matches, plus an informational `resolved_reference` on rfq_03 line 3.

### Threshold comparison and the choice of 0.90

| Review threshold | Precision | Recall | Review rate | Auto-accepted | Wrong auto-accepts |
|---|---|---|---|---|---|
| 0.70 | 1.000 | 1.000 | 10.5% | 17 | 0 |
| 0.80 | 1.000 | 1.000 | 10.5% | 17 | 0 |
| **0.90** | **1.000** | **0.824** | **26.3%** | **14** | **0** |

**The rule:** pick the highest threshold that keeps auto-accepted precision at 100%. If none reaches it, fix the matcher rather than the threshold. All three candidates reached 100%, so 0.90 was selected.

**Why 0.90 is the right default:**
- A wrong part that skips review becomes a wrong quote. That costs more than the 30–60 seconds a reviewer needs to confirm a correct suggestion.
- On these 19 lines, 0.70 and 0.80 also had zero errors. But the correct description matches scored as low as 0.82, so the margin above 0.80 is thin, and a sample of 17 matches can't show that a lower threshold is safe.
- At 0.90, every description match below that score goes to a reviewer, together with its candidates. Exact part-number and verified cross-reference matches (0.95–0.99) and discontinued replacements (0.90) still go straight through.
- 0.70 would have a further problem in production: LLM picks are capped at exactly 0.70, so they would skip review.

**The cost:** recall drops from 1.000 to 0.824, and the review rate rises from 10.5% to 26.3%. Across all six RFQs, 15 of 29 lines go to review. Part numbers are unchanged; only `needs_review` changes.

**The fix the comparison found:** a discontinued replacement scored 0.95 − 0.05, which is 0.8999… in floating point. It was reported as 0.9 but treated as below 0.90 and sent to review. The review decision now uses the rounded confidence, the same value that is reported. A regression test covers it.

### Trade-offs between precision, recall and human review

- **Precision** measures the risk of a wrong item reaching a customer.
- **Recall** measures how much work the system takes off reviewers.
- **The review queue** absorbs the difference between the two. Raising the threshold moves borderline matches from "accept" to "check": precision is protected, recall falls and reviewer hours rise. Lowering it does the opposite.
- **When the threshold can come down:** once reviewer corrections show that description matches at 0.82–0.89 are almost always right, lower it per match method, backed by data. Until then, 0.90 keeps the system trustworthy while it earns that data.

### Caveats

- These metrics come from 19 lines in three RFQs, and the matcher was developed against those same RFQs. They show the pipeline behaves consistently on these files; they are not an estimate of accuracy on new traffic.
- rfq_04–06 have no answer key. Their outputs were checked by hand against the stated requirements.

## Production

### Architecture

```mermaid
flowchart TD
    A[Email inbox / EDI / portal upload] --> B[Ingestion: store raw message and attachments, assign rfq_id, dedupe]
    B --> C{Detect format}
    C -->|email text| D1[Text reader]
    C -->|PDF| D2[PDF table reader]
    C -->|Excel / CSV| D3[Sheet reader]
    C -->|photo / scan| D4["OCR transcriber (async queue)"]
    C -->|unknown| S[Stub RFQ: flag stub, route to review]
    D1 --> E[Extraction: lines, quantities, units, amendments, non-item rows]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> V{Validation}
    V -->|schema, quantity, unit, line-count checks fail| S
    V -->|ok| CR[Customer resolution: domain + name]
    CR --> M["Matching: RL part no. → cross-ref → replaced_by → description → constrained LLM → abstain"]
    M --> CA{"Confidence assessment: confidence ≥ 0.90 and no review flags?"}
    CA -->|yes| Q[Quote drafting: price, contract terms, warehouse availability]
    CA -->|no| HR[Human review queue: candidates, evidence, flags]
    S --> HR
    HR -->|approve / correct| Q
    HR -->|corrections| FB[(Feedback store: aliases, cross-ref additions, gold set)]
    FB -.->|reviewed updates| M
    FB -.->|weekly evaluation and threshold recalibration| CA
    Q --> QA{Quote-level check: any line still unresolved?}
    QA -->|yes| HR
    QA -->|no| OUT[Sales rep approves draft quote, then sends]
    B -.->|fails after retries| DLQ[(Dead-letter queue)]
    E -.->|fails after retries| DLQ
    M -.->|fails after retries| DLQ
    DLQ -.->|alert, visible as failed RFQ| HR
    M --> OBS[(Metrics and logs)]
    HR --> OBS
```

**Scope:** the repository implements everything from ingestion through confidence assessment, as batch processing of files. Quote drafting (pricing, contract terms, availability), the review UI and the feedback store are the production design; they are not built yet.

**Deployment:** stateless workers behind a queue, one message per RFQ. The catalogue and cross-reference are loaded at startup and reloaded on change. The matcher index takes about 0.36 s to build for 200 products. Raw inputs, extracted lines and every decision are stored, so each output can be replayed and audited.

### Reliability, data residency and approval

- **Retries:** each stage (ingest, extract, match, draft) reads from its own queue (e.g. SQS). Transient errors such as LLM/OCR 429s, 5xx responses and timeouts are retried with exponential backoff and jitter, up to 3 attempts. Deterministic failures, such as an unparseable file, are not retried; they become a stub RFQ.
- **Dead-letter queue:** a message that exhausts its retries moves to the stage's DLQ. Any DLQ depth above zero raises an alert, and the RFQ appears in the review queue as "processing failed", so nothing disappears. After a fix, the messages are redriven from the DLQ.
- **Idempotency:** `rfq_id` is derived from the email Message-ID plus a SHA-256 of each attachment. Stage results are written with conditional puts keyed by (`rfq_id`, stage, pipeline version). Queues deliver at least once, so a duplicate or replayed message must not create a second quote; these keys ensure it doesn't. LLM answers are cached by prompt hash, so a retry gets the same choice.
- **Asynchronous OCR:** photos go to a separate OCR worker. The RFQ waits as "awaiting OCR" with a timeout (e.g. 15 min); after that it falls back to a stub for review. Text attachments in the same RFQ are processed meanwhile. Transcribed lines always carry `handwritten_ocr` and are always reviewed.
- **US data residency:** storage, queues, compute and logs run in US regions only. LLM and OCR calls go to US-region endpoints, either Bedrock in a US region (`LLM_PROVIDER=bedrock`, `LLM_REGION`) or a vendor's US-residency offering, with zero data retention. Data is encrypted at rest (KMS) and in transit (TLS). Matching prompts contain only line text and catalogue candidates; OCR sends the whole image, so it uses the same US-only endpoint. Logs are redacted, and raw inputs follow a defined retention period.
- **Human approval:** auto-accepted lines skip line review but never quote approval. A sales rep approves every quote before it is sent, and price or margin overrides above a set limit need manager sign-off. Each approval records user, time and pipeline version for audit.

### Extraction failures and new RFQ formats

- **No silent drops.** Every reader returns either lines or a stub with a reason, as rfq_04 does today. A parse error, an unknown MIME type, an empty table or a password-protected PDF all become a stub RFQ in the review queue. The customer is still resolved where possible.
- **Validation before matching:**
  - lines with neither a part number nor a description are rejected
  - quantities must be positive numbers or explicitly `null` with a flag
  - units must map or be flagged
  - PDF/Excel line counts are checked against the number of table rows
  - an RFQ with zero lines but an attachment is treated as an extraction failure, not an empty request
- **New formats:**
  - Detect the format from MIME type and content, not the file extension.
  - Sheets and PDFs: find columns from header synonyms, so a new layout usually needs a synonym entry rather than code.
  - Genuinely new layouts: an LLM extraction step with strict schema output, run as a fallback and checked by the same deterministic validation. Its lines are always reviewed until that layout has a test fixture.
  - Every new format gets a fixture and tests before it is trusted.
- **Photos:** enable `--ocr` (vision transcription) behind validation. Transcribed lines keep a `handwritten_ocr` flag and always go to review.

### Monitoring, operational metrics and alerts

| Metric | Why it matters | Alert (initial value, tune after 2 weeks) |
|---|---|---|
| Extraction failure / stub rate, by format and by sender | a new format or a broken reader | > 5% of RFQs over 1 day, or any sender at 100% |
| Lines per RFQ, and RFQs with zero lines | silent extraction loss | zero-line RFQs with an attachment > 0 |
| Review rate | reviewer load; drift in input or catalogue | > 1.5× the 7-day baseline |
| Override rate on auto-accepted lines (reviewer or customer changed the part) | **the live precision measure** | > 1% over 7 days, or 2 overrides in a day |
| Abstention rate, and `not_carried` rate | catalogue gaps; demand for unlisted items | > 1.5× baseline |
| Match method mix (part no. / cross-ref / description / LLM) | a falling cross-reference share means stale cross-references | weekly review, no page |
| Confidence distribution by method | calibration drift | weekly review |
| LLM calls, error rate, latency p95, spend | dependency health and cost | error rate > 5%, or spend > 2× budget |
| `customer_not_found` rate | unknown domains; CRM out of date | > 10% of RFQs |
| Queue age and time to draft quote | the SLA customers feel | oldest RFQ > 4 business hours |

Every decision is logged with its `rfq_id`, line, method, confidence, flags, candidates and model version, which allows any quote to be audited.

### Processing cost and latency

**Measured** on a laptop, median of 5 runs, the six data-pack RFQs (29 lines):

| | Result |
|---|---|
| Startup (catalogue load and index build, 200 products) | 0.36 s |
| Email text RFQs (rfq_01, rfq_05, rfq_06) | ~1 ms each |
| Excel RFQ (rfq_03) | ~4 ms |
| PDF RFQ (rfq_02) | ~19 ms |
| LLM fallback calls made | **0**: every line was decided deterministically, so LLM spend for these RFQs was $0 |
| LLM prompt size for one fallback call (system prompt, 5 candidates and schema) | ~1,770 characters, about 440 tokens |
| Lines sent to review at 0.90 | 5/19 on the evaluated RFQs; 15/29 across all six |

**Estimated** for production. These are not measured; they assume 400 RFQs/week at ~5 lines each, the average in the data pack, so ~2,000 lines/week:

| | Estimate | Assumption |
|---|---|---|
| LLM fallback | 100–300 calls/week; **~$0.15–0.45/week** | 5–15% of lines reach the fallback; ~450 input and ~60 output tokens per call at GPT-4.1 list price ($2 / $8 per million tokens, to be checked against current pricing) |
| Photo OCR | 20–40 photos/week; **~$0.10–0.40/week** | 5–10% of RFQs are photos; ~1.5k input and ~300 output tokens each |
| LLM call latency | 1–3 s per call; OCR 5–15 s per photo | typical API latency; not measured here |
| Compute | negligible: well under a second per RFQ deterministically | scales from the measured timings above |
| **Reviewer time (dominant cost)** | **~6.5–13 hours/week** | 26–52% of lines reviewed (the measured range above) at ~45 s each |

The model bill is tiny. The real cost is reviewer time, so the main lever is safely lowering the review rate, as the next section describes.

### How reviewer corrections improve the system

1. **Capture structured feedback**, not free text. For each line: the original text, customer, suggested part and confidence, the reviewer's chosen part, and a reason code (wrong size, wrong unit, substitute accepted, not carried, and so on).
2. **Customer alias table:** a confirmed mapping from a customer's own wording or part number to a Ridgeline part becomes an exact-lookup step before description matching. It is scoped to that customer, with confidence 0.95. This is the biggest and safest win, because customers re-order the same items.
3. **Cross-reference growth:** confirmed competitor-to-Ridgeline mappings are proposed as cross-reference rows with a `last_verified` date, and a product owner approves them. The supplied cross-reference is incomplete on purpose.
4. **Vocabulary:** frequent misses (synonyms, abbreviations, spec spellings) become reviewed additions to the tokeniser's synonym table, each with a test.
5. **Gold set and recalibration:** every reviewed line joins a labelled evaluation set. A weekly job re-runs `evaluation/evaluate.py` on it and recalculates precision and recall per match method and confidence band. A threshold is lowered for a method only when its auto-accepted precision on recent reviewed data stays at or above the target.
6. **Guardrail:** corrections never update matching automatically. Every change is reviewed, versioned and evaluated before release, so one bad correction can't spread across quotes.

### What to prioritise in the next 2 weeks

1. **Week 1: real evaluation data.** Collect 100–200 historical RFQs with the quotes that were actually sent and label them. The current 19-line evaluation set is too small and too familiar to set thresholds. Re-run the threshold comparison per match method.
2. **Week 1: shadow mode.** Run the pipeline on the live inbox without sending anything. Compare its lines with what sales reps actually quoted, and measure extraction failures by format and sender.
3. **Week 1–2: review workflow and feedback capture.** A minimal review screen showing candidates, evidence and flags, with structured corrections stored, plus the customer alias table. This is the main lever on reviewer hours.
4. **Week 2: monitoring.** The override rate, review rate, stub rate and queue-age alerts from the table above, before any line is auto-accepted in production.
5. **Week 2: photo OCR behind validation,** plus header-synonym coverage for the PDF and sheet layouts that shadow mode surfaces.
6. **Deferred until data supports it:** lowering the threshold, broader LLM use, and automatic quote sending.
