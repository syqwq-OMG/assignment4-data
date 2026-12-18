# CS336 Assignment 4: Data Cleaning & Curation Plan

## 1. Task Context & Constraints

Based on `doc/assign4-ecnu.md` and `doc/cs336_assignment4_data.pdf` (Stanford CS336 Spring 2026 Assignment 4), our objective is to transform raw Common Crawl WET files into a high-quality, GPT-2-tokenized pretraining corpus that minimizes validation loss on **Paloma `c4_100_domains`**.

| Item | Specification (ECNU Course Setup) |
| :--- | :--- |
| **Raw Input Data** | 1,000 raw Common Crawl WET files (`CC-MAIN-2024-51-wet-100g/`, ~86 GB compressed, multilingual, unfiltered, high harmful-content ratio) |
| **Validation Target** | `paloma_c4_100_domain.bin` (GPT-2 tokenized, `np.uint16`, `<\|endoftext\|>` = `50256`) |
| **Fixed Model** | GPT-2 small-style Transformer (`d_model=768, d_ff=2048, num_layers=12, num_heads=12, context_length=512, vocab_size=50257`) |
| **Training Budget** | `train_batch_size=128`, `train_steps=100,000`, `context_length=512` → **6.55B total training tokens sampled** (`128 × 512 × 100,000`) |
| **Evaluation Metric** | Arithmetic mean of the **last 8 validation losses (`eval_loss`)** logged every 2,000 steps (steps 86k–100k) |
| **Hard Rules** | Do **not** modify model/training hyperparameters. Using `paloma_c4_100_domain.bin` to analyze distributions or train filters/classifiers is **allowed**, but copying any validation data into the training set is **strictly forbidden**. |

---

## 2. Insights from High-Scoring CS336 Assignment 4 Implementations & Leaderboards

From reviewing the official Stanford CS336 Assignment 4 leaderboard (`stanford-cs336/assignment4-data-leaderboard`, `stanford-cs336/spring2024-assignment4-data-leaderboard`), student writeups (e.g., Pinlin Xu's CS336 review), and open-source community solutions (e.g., `bigohofone/stanford-cs336-assignment4-solution`, `Melody-Zhou/stanford-cs336-spring2025-assignments`, `thepowerfuldeez/cs336_solutions`), top verified runs achieve **~3.19–3.31 validation loss** on `c4_100_domains` (e.g., Herman Brunborg: `3.19456`, Brandon Snider: `3.19477`, Ramgopal Venkateswaran: `3.22628`, Stephen Ge: `3.24000`, Pinlin Xu: `3.31111`), compared to ~3.6–4.0+ for basic heuristic baselines.

Key lessons that drive top scores:

1. **Match the C4 Formatting & Distribution**:
   - `c4_100_domains` is sampled from the top 100 domains of **C4** (Colossal Clean Crawled Corpus), which itself was constructed from Common Crawl WET using strict line-level cleaning (keeping lines ending in terminal punctuation, dropping short/boilerplate/JS/cookie/code lines, enforcing ≥3 sentences).
   - Always decode and inspect `paloma_c4_100_domain.bin` first to verify exact formatting (newline style, punctuation, document length distribution, `<|endoftext|>` placement) so training text matches the validation distribution.
2. **Model-Based Quality + Target-Alignment Filtering is the Biggest Lever**:
   - Heuristic rules alone (Gopher/C4) remove obvious garbage, but **fastText quality/domain classifiers** (trained with Paloma `c4_100_domains` and/or Wikipedia-referenced pages / DCLM-style positives vs. random Common Crawl negatives) produce the largest drop in validation perplexity.
3. **Avoid Out-of-Distribution Placeholder Injection**:
   - While PII masking (`|||EMAIL_ADDRESS|||`, `|||PHONE_NUMBER|||`, `|||IP_ADDRESS|||`) is required for passing the `cs336_data` unit tests, `paloma_c4_100_domain.bin` does not contain those literal placeholder strings. Injecting them aggressively into the training corpus can hurt perplexity; keep PII masking modular for tests and evaluate carefully (or skip placeholder injection) in the final LM training mix.
4. **Right-Size the Final Token Count (Quality vs. Repetition Trade-off)**:
   - Because training samples **6.55B tokens** randomly via `get_batch`, filtering down to too few tokens (e.g., <0.5B → >13 epochs) causes overfitting, while keeping too many noisy tokens (>10B) dilutes quality.
   - Following data-constrained scaling laws (Muennighoff et al.) and leaderboard findings, targeting **~2.0B–4.5B ultra-clean, deduplicated tokens (~1.5–3.3 epochs)** is the sweet spot.
5. **Deduplication + Decontamination**:
   - Combining **exact URL/document dedup**, **exact line dedup** (strips site-wide headers/footers/menus), and **MinHash + LSH fuzzy document dedup** removes template spam and improves sample efficiency.
   - Explicit n-gram decontamination against `paloma_c4_100_domain.bin` guarantees zero validation leakage.
6. **Engineering Throughput**:
   - Use `fastwarc` + `ProcessPoolExecutor` in a cheap-to-expensive funnel, and use `tiktoken` (`gpt2`) for tokenization (10–20× faster than HuggingFace `AutoTokenizer` with identical token IDs).

---

## 3. End-to-End Data Cleaning Pipeline

### Stage 0: Exploratory Data Analysis (EDA) on Validation & Raw WETs
Before filtering a single file:
- Decode the first 200+ documents from `paloma_c4_100_domain.bin` using GPT-2 tokenizer.
- Measure validation statistics: document length distribution (tokens & words), lines per document, terminal punctuation rate, newline formatting (`\n` vs `\n\n`), and vocabulary/topic profile.
- Inspect 30 random records from `CC-MAIN-2024-51-wet-100g/` to catalog dominant failure modes (non-English pages, adult/gambling spam, navigation/boilerplate lines, SEO link farms).

---

### Stage 1: Streaming WET Parsing & Cheap Pre-Filters (Per-File Parallel)
Iterate over each `.warc.wet.gz` using `fastwarc.warc.ArchiveIterator` (`WarcRecordType.conversion`):
1. **URL & Domain Pre-Filter (`tldextract`)**:
   - Extract domain/URL from `WARC-Target-URI`.
   - Drop obvious non-content/spam/adult URL patterns (e.g., `/wp-login`, `/cart`, `/checkout`, known adult/casino/spam keywords in domain/path).
   - Retain domain metadata alongside each document for downstream analysis and optional domain-stratified weighting.
2. **Fast Character/Byte Bounds**:
   - Drop empty or extremely short (<250 chars) or abnormally massive (>500k chars) records before running any ML model.
   - Drop records with excessive non-UTF8 replacement characters (`\ufffd`) or non-ASCII ratio (>15% non-ASCII characters).

*Expected retention after Stage 1*: ~75–85% of raw records (very cheap, CPU-bound streaming).

---

### Stage 2: Language Identification (`fastText lid.176.bin`)
Since the ECNU dataset provides **1,000 raw multilingual WET files** (not pre-filtered for English):
- Normalize newlines to spaces and run `lid.176.bin` on the first ~2,000 characters (fast and accurate).
- Keep only documents predicted as `__label__en` with confidence **`p(en) >= 0.80`** (tune between `0.70` and `0.85` based on EDA; `0.80` removes broken/mixed-language machine-translated pages while retaining clean English).

*Expected retention after Stage 2*: ~35–45% of raw records (~25–35B English tokens remaining).

---

### Stage 3: Line-Level Cleaning (C4-Aligned Boilerplate Stripping)
Raw WET files preserve visible menu bars, login buttons, cookie notices, and footers. Clean each document at the line level before document-level scoring:
1. **Unicode & Whitespace Normalization**:
   - Normalize Unicode (NFKC where safe or clean control chars), collapse excessive spaces/tabs, strip leading/trailing whitespace per line.
2. **C4-Style Line Filtering**:
   - Remove lines containing boilerplate triggers: `"javascript"`, `"cookies"`, `"privacy policy"`, `"terms of use"`, `"terms of service"`, `"all rights reserved"`, `"sign up"`, `"log in"`, `"subscribe to our newsletter"`, `"lorem ipsum"`.
   - Remove lines with `{` or `}` (embedded JS/CSS/JSON).
   - Remove short navigation/menu lines (<3 words) that do not end in terminal punctuation (`.`, `!`, `?`, `"`, `'`, `”`).
   - Optionally (ablate on proxy runs): test strict C4 rule (drop *all* lines not ending in terminal punctuation) vs. relaxed rule (keep headings/titles if followed by prose, drop isolated menu fragments).
3. **Empty / Short Document Re-Check**:
   - After line cleaning, drop documents with fewer than **3 sentences** or **50 words**.

*Expected retention after Stage 3*: ~20–30% of raw records (dramatically cleaner text).

---

### Stage 4: Heuristic Quality Filtering (Gopher + FineWeb/MassiveWeb Rules)
Apply fast deterministic filters to remove low-quality prose, SEO spam, and repetitive junk:
1. **Gopher Core Rules (Assignment Required)**:
   - Word count in `[50, 100_000]` (for `context_length=512`, also verify upper bound e.g. `<= 50_000`).
   - Mean word length in `[3.0, 10.0]` characters.
   - Fraction of lines ending with ellipsis (`"..."`) `<= 0.30`.
   - Fraction of words containing at least one alphabetic character `>= 0.80`.
2. **Extended Gopher / FineWeb Heuristics**:
   - Symbol-to-word ratio (`#`, `...`) `<= 0.10`.
   - Bullet-point line ratio `<= 0.90`.
   - English stop-word presence: document must contain at least 2 common English stop words (`the`, `be`, `to`, `of`, `and`, `that`, `have`, `with`).
   - **Repetition Filters (Gopher Appendix A)**:
     - Duplicate line fraction `<= 0.30`; duplicate paragraph fraction `<= 0.30`.
     - Top 2-gram / 3-gram / 4-gram character fraction below Gopher thresholds (0.20 / 0.18 / 0.16) to eliminate repetitive keyword-stuffed SEO pages.
   - **FineWeb-style Line/Punctuation Ratio**:
     - Fraction of characters in short lines or all-caps lines below threshold.

*Expected retention after Stage 4*: ~12–20% of raw records.

---

### Stage 5: Harmful Content Filtering (Dolma fastText Classifiers)
Raw CC-MAIN-2024-51 contains a high proportion of NSFW/adult and toxic pages (explicitly warned in `doc/assign4-ecnu.md`):
- Run Dolma pre-trained fastText models:
  - `dolma_fasttext_nsfw_jigsaw_model.bin` (NSFW)
  - `dolma_fasttext_hatespeech_jigsaw_model.bin` (Hate/Toxic speech)
- Filter out documents classified as `nsfw` or `toxic` above tuned thresholds (start with `p(nsfw) >= 0.80`, `p(toxic) >= 0.80`, calibrated by manually inspecting 20–50 borderline examples to avoid false positives on news/medical/legal articles).
- *Note on PII Masking*: Implement `mask_emails`, `mask_phone_numbers`, `mask_ips` cleanly in `cs336_data/` for unit tests. For the LM training set, do **not** inject `|||EMAIL_ADDRESS|||`-style tokens unless proxy validation proves it does not degrade `c4_100_domains` loss.

*Expected retention after Stage 5*: ~10–18% of raw records.

---

### Stage 6: Deduplication & Validation Decontamination
Perform deduplication **before** final quality-threshold selection (or exact-dedup before scoring, fuzzy-dedup after scoring to save RAM):

1. **Exact URL & Document Hash Deduplication**:
   - Compute 64-bit `xxhash`/`mmh3` of normalized URL and normalized document text; keep first occurrence.
2. **Exact Line Deduplication (Two-Pass Hashed Counter)**:
   - Pass 1: Hash every line (e.g., 64-bit hash) across the corpus and count occurrences (or cap frequency at 2 in a compact byte array / bloom-like structure to stay well within RAM).
   - Pass 2: Drop lines appearing >1 time across documents (or >K times, e.g., K=3, so common short sentences aren't over-stripped while site-wide boilerplate is completely removed; note the unit test requires strict `count == 1`).
   - Re-check minimum document length (`>= 50` words) after line removal.
3. **Fuzzy Document Deduplication (MinHash + LSH)**:
   - Normalize text (NFD Unicode, strip accents, lowercase, strip punctuation, normalize whitespace).
   - Compute **5-word n-gram** MinHash signatures with **`num_hashes = 128`**, **`num_bands = 16`** (`r = 8` rows per band; S-curve inflection at Jaccard $\approx (1/16)^{1/8} \approx 0.71$, high recall for Jaccard $\ge 0.80$).
   - Verify true Jaccard similarity `>= 0.80` on candidate pairs, cluster via Union-Find, and retain the **highest quality-score document** (rather than random) from each duplicate cluster!
4. **Validation Decontamination (Mandatory Compliance)**:
   - Extract all 13-word n-grams (and 8-word n-grams for short docs) from `paloma_c4_100_domain.bin`.
   - Remove any training document that shares an exact 13-gram (or high n-gram overlap) with any validation document. Log the exact count of decontaminated documents.

---

### Stage 7: Model-Based Quality & Domain-Alignment Scoring (The Key Leaderboard Lever)
Train and combine **two fastText classifiers** (fast CPU training & inference on millions of docs):

1. **Classifier A — Paloma `c4_100_domains` Alignment Classifier**:
   - **Positives**: Decoded documents from `paloma_c4_100_domain.bin` (split 80/20 into train/dev for classifier evaluation; never included in LM training data).
   - **Negatives**: Random sample (e.g., 5×–10× size of positives) of Stage-4/5-passing CC WET documents.
   - **fastText hyperparameters**: `wordNgrams=2`, `dim=64`, `lr=0.1`, `epoch=5`, `minCount=5`, `bucket=2000000`, `loss='softmax'`.
   - Produces score $s_{\text{paloma}}(d) \in [0, 1]$.
2. **Classifier B — General Web Quality Classifier (Wikipedia-Links / Educational Quality)**:
   - **Positives**: Clean English text from Wikipedia-referenced URLs (as in PDF Section 2.7) and/or high-quality reference domains (e.g., Wikipedia, academic, reputable news).
   - **Negatives**: Random English CC WET pages.
   - Produces score $s_{\text{qual}}(d) \in [0, 1]$.
3. **Combined Scoring & Token-Budget Thresholding**:
   - Combined score: $S(d) = \alpha \cdot s_{\text{paloma}}(d) + (1 - \alpha) \cdot s_{\text{qual}}(d)$ (e.g., $\alpha \in \{0.7, 0.85, 1.0\}$, ablated via proxy runs).
   - Sort/histogram all deduplicated documents by $S(d)$ and select a threshold $\tau$ that yields our target token budget:
     - **Candidate A (High Precision)**: Top ~2.0B tokens (~3.3 epochs)
     - **Candidate B (Balanced)**: Top ~3.5B tokens (~1.9 epochs)
     - **Candidate C (High Recall)**: Top ~5.5B tokens (~1.2 epochs)
   - *Optional enhancement*: **Soft Domain Reweighting / Upsampling** — instead of a hard cutoff, inspect the top 100 domains in our high-scoring pool and cap any single domain at e.g. 5% of tokens so one domain doesn't dominate the corpus.

---

### Stage 8: Global Shuffling & Fast Tokenization (`.bin` Generation)
1. **Global Document Shuffle**:
   - Shuffle surviving documents globally with a fixed seed (`seed=42`) so consecutive sequences in the `.bin` file are independent across crawl segments and domains.
2. **Tokenization**:
   - Use `tiktoken.get_encoding("gpt2")` with `ProcessPoolExecutor` (verified via unit test to produce 100% identical token IDs to `AutoTokenizer.from_pretrained("gpt2")`).
   - Append `<|endoftext|>` (`50256`) after every document.
   - Stream chunks directly into a `np.uint16` binary file (`train_clean.bin`) to avoid holding tens of gigabytes of Python `int` lists in RAM.
3. **Sanity Verification**:
   - Verify file size (`bytes / 2 == total_tokens`), check token ID range (`0 <= id <= 50256`), decode 10 random 512-token slices to confirm clean formatting and zero artifacts, and verify zero overlap with `paloma_c4_100_domain.bin`.

---

## 4. Engineering & Compute Plan (1,000 WET Files ≈ 86 GB)

| Aspect | Design Choice |
| :--- | :--- |
| **Parallelism** | `concurrent.futures.ProcessPoolExecutor` over files (1,000 WET files → naturally sharded). Each worker loads fastText models once per process via `initializer`. |
| **Memory Safety** | Stream records one-by-one from `.warc.wet.gz` into sharded `.jsonl.gz` outputs. For exact line dedup & MinHash-LSH on ~15 GB RAM machines, use partitioned/bucketed hashing (e.g., 16 hash buckets on disk) so peak RAM stays under 8 GB. |
| **Telemetry** | Log exact counts of documents & bytes kept/dropped at every stage into a JSON report (`filter_stats.json`) to satisfy the assignment breakdown requirement and catch overly aggressive filters immediately. |
| **Reproducibility** | Keep `cs336_data/` primitives cleanly separated for `uv run pytest`, and place production pipeline scripts under `scripts/data_pipeline/` with YAML/CLI configs. |

---

## 5. Iterative Validation & Ablation Roadmap

Rather than running one blind 100k-step training job, we follow a disciplined 4-phase validation loop:

1. **Phase 1 — Unit Tests & Primitives (`cs336_data/`)**:
   - Implement all adapters in `tests/adapters.py` (`extract_text`, `langid`, `pii`, `toxicity`, `gopher`, `quality_classifier`, `exact_dedup`, `minhash_dedup`) and pass `uv run pytest`.
2. **Phase 2 — Pipeline Dry-Run on 20 WET Files (~2% Sample)**:
   - Run Stages 1–8 on 20 WET files.
   - Verify throughput (extrapolate runtime for 1,000 files), inspect funnel drop rates, and manually audit **20 kept documents** and **20 dropped documents** (checking false positives/negatives at each filter).
3. **Phase 3 — Fast Proxy Training Ablations (5k–10k Steps)**:
   - Train the fixed model for 5,000–10,000 steps (evaluating every 1,000 steps on `paloma_c4_100_domain.bin`) to compare:
     - `Exp 0`: English + Gopher baseline
     - `Exp 1`: + C4 line cleaning + Harmful filter + Deduplication
     - `Exp 2`: + Paloma-aligned fastText classifier (Top 2.0B vs 3.5B vs 5.5B tokens)
     - `Exp 3`: + Combined Paloma + General Quality classifier (ablate $\alpha$ and strict vs. relaxed C4 line rules)
4. **Phase 4 — Full 100k-Step Final Run**:
   - Run the winning pipeline configuration on all 1,000 WET files, verify zero validation leakage, train for the full `100,000` steps with W&B / SwanLab logging enabled, and verify the mean of the last 8 `eval_loss` checkpoints.
