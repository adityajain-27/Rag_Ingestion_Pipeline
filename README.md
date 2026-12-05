# TriageIngest

**Efficient heterogeneous data ingestion for retrieval-augmented generation: budget-aware, page-level routing between extraction paths.**

B.Tech research project, Department of Computer Engineering and Applications, GLA University, Mathura (session 2026-27).

Retrieval-augmented generation (RAG) can only answer from what ingestion extracted. Real document collections mix typed text,
tables, scanned pages, charts and spreadsheets. Reading only the text layer loses every scan and chart; running OCR and table
parsing on every page spends most of the time on pages that never needed it. TriageIngest looks at each page cheaply, predicts
how many extra questions a more expensive reading would make answerable and how long it would take, and spends a time budget
where the predicted gain per second is highest. Every page, whichever path read it, goes into one hybrid index, and an LLM
answers from it.

## TL;DR

| Setup (router at a 30% budget) | Synthetic benchmark (exact answer locations) | Real documents, held-out (OHR-Bench) |
|---|---|---|
| Test data | 4 splits: 216 documents, 1,605 pages and CSV files, 3,743 questions | 60 unseen PDFs: 548 pages, 226 questions |
| Fast everywhere (text layer only) | recall@5 0.653 in 0.2 s per split | 0.628 in 1.5 s |
| Heavy everywhere (OCR + tables + SQL) | 0.936 in 162 s | 0.690 in 577 s |
| **TriageIngest page router** | **0.793 in 41 s** (85% of heavy's recall in 25.5% of its time) | **0.686 in 195 s** (-0.4 points [-7.5, +6.0] in 34% of the time) |
| Router vs. random pages, same budget | +6.1 points [+4.0, +8.0] | +4.6 points (no interval) |
| Router vs. the same router choosing per document | +0.8 points [-0.9, +2.6] | 0.0 (0.686 for both, no interval) |

Brackets are 95% paired-bootstrap intervals over documents. In plain words: the router gives a working accuracy-for-time dial
and beats spending the same budget on random pages (significantly on synthetic data; on real data by 4.6 points, without an
interval). It does not clearly beat the simpler choice of one path per document, and on real documents its difference from
heavy extraction everywhere is not significant. Ten follow-up improvement switches were tested on the development split, and
six of them (in five ablations) once more on the held-out splits; none passed our accept rule
([Section 7.6](#76-improvement-experiments)).

**Status (December 2026):** complete for the B.Tech evaluation. The default pipeline is the one described below; every
improvement experiment stays behind a switch that is off by default.

## Contents

1. [How it works](#1-how-it-works)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Command-line reference](#4-command-line-reference)
5. [Data](#5-data)
6. [Evaluation method](#6-evaluation-method)
7. [Results](#7-results)
8. [Reproducing the results](#8-reproducing-the-results)
9. [Improvement switches and experiment workflow](#9-improvement-switches-and-experiment-workflow)
10. [Repository layout](#10-repository-layout)
11. [Tests](#11-tests)
12. [Limitations](#12-limitations)
13. [Papers, report and slides](#13-papers-report-and-slides)
14. [Team, credits and citation](#14-team-credits-and-citation)

## 1. How it works

![TriageIngest architecture: input files, profiler, router and budget planner, three extraction paths, one store; offline calibration; question answering](report/build/figs/fig3_1_architecture.png)

Every PDF page, image, spreadsheet sheet or text file is one routable unit. Ingestion has four stages (A in the figure), the
router is trained once offline (B), and questions are answered from the shared store (C).

### 1.1 Profiler

The profiler computes 11 cheap features per unit from the PDF text layer and object list, without OCR: `n_words`, `digit_ratio`,
`num_tok_frac`, `num_line_frac`, `n_lines`, `n_imgs`, `img_area`, `n_draw`, `has_text`, `fmt_csv`, `avg_word_len`. It takes
about 2 ms per page (0.5% of heavy extraction time). A page with no words and one full-page image is probably a scan, many
numeric lines suggest a table, and an image plus a caption suggests a chart.

### 1.2 Three extraction paths

| Path | What it does | Good at | Weak at | Time per page (synthetic) |
|---|---|---|---|---|
| **fast** | text layer, 120-word chunks with 20-word overlap | running text | scans and charts give nothing; tables are flattened | under 1 ms |
| **medium** | PyMuPDF `find_tables`, cells rebuilt from word positions, Markdown table chunks (header repeated every 12 rows) with the line above the table as caption; the rest of the page as text | digital tables, CSV | scans and charts | 20-35 ms on text and table pages |
| **heavy** | medium's tables as row-serialised `Column=value` chunks (8 rows per chunk) plus a SQLite table store. Scanned pages (fewer than 20 words): 200 dpi render, grid-line removal, Tesseract `--psm 6`, table recovery from the OCR lines. Pages with images: Tesseract `--psm 11` on the raster, added to the text | everything, including scans and charts | slow; poor scans still lose table structure | 1.6-1.7 s per scan, 0.7 s per chart, 20-35 ms on text and table pages |

Scans and charts are 29% of the synthetic pages but take 95.5% of heavy extraction time, which is why routing matters.

### 1.3 Learned router and budget planner

**Calibration (offline, once).** All three paths run on every page of a calibration split. Each page is labelled with its
*gain* (extra questions answerable from that page's own output, compared with fast) and its measured seconds per path. Four
random forests (300 trees each) learn gain(medium), gain(heavy), log-time(medium) and log-time(heavy) from the 11 features.
Predictions are made monotone (heavy gain at least medium gain, heavy time at least medium time).

**Planning (at ingestion).** The budget is a fraction β of the extra time heavy-everywhere needs over fast-everywhere. The
planner solves a multiple-choice knapsack greedily:

```math
\max_{l}\ \sum_{u} \hat G_{u,\,l(u)} \quad \text{subject to} \quad \sum_{u} \big(\hat C_{u,\,l(u)} - \hat C_{u,\,\mathrm{fast}}\big) \le B = \beta \sum_{u} \big(C_{u,\,\mathrm{heavy}} - C_{u,\,\mathrm{fast}}\big)
```

For each page it builds the upgrade steps (fast to medium, medium to heavy, or fast to heavy), sorts all steps by predicted
gain per second, and applies them while the extra time stays within B. Steps with a predicted gain below 0.1 question are
skipped as regressor noise. β = 0 keeps everything on fast; β = 1 allows heavy-everywhere's time but still leaves pages that
gain nothing on fast. In the experiments B is computed from measured times; the command-line tool uses predicted times, since
nothing has been extracted yet.

### 1.4 One index for every path

Every chunk starts with a `[file pN]` tag and goes into one index. A question is scored by BM25, TF-IDF (1-2-grams) and an
entity graph (chunk-entity links for capitalised names and codes such as `T1234`, IDF edge weights, hub entities pruned,
2-hop personalised PageRank). The three ranked lists are fused by reciprocal-rank fusion: each of a list's top 50 chunks
scores 1/(60 + r), with r counted from 0. Tables from the heavy
path also go into an in-memory SQLite store that answers point lookups (a row entity plus a column named in the question,
disambiguated by a table code if present). This fusion was chosen on the calibration split. A dense list (LSA,
sentence-transformers MiniLM, or MiniLM, bge-small and e5-small through fastembed) is available but off by default: it lowered
ranking quality on synthetic data and gave no significant gain on real data.

### 1.5 Answer generation

`src/generate.py` sends the top-5 chunks and the SQL value to an LLM through Groq's OpenAI-compatible API (default
`qwen/qwen3.8-27b`, temperature 0, reply with the answer value or `NOT FOUND`). The generator is identical for every ingestion
setup, so differences in answers come from ingestion alone. Every call is cached in a JSONL file, so an interrupted run resumes
for free. Several keys (`GROQ_API_KEY`, `GROQ_API_KEY_2` to `_9`) are used in turn, and a key whose daily quota is used up is
dropped for the rest of the run. Metrics are exact match, token F1, numeric match, abstention and a deterministic faithfulness
check (does the answer occur in the context the model was given?).

### 1.6 Supported formats

| Input | Unit | How it is read |
|---|---|---|
| PDF with a text layer | page | all three paths |
| Scanned PDF | page | no text layer, so only heavy (OCR) reads it |
| PNG, JPG/JPEG, TIFF, BMP | image | converted to a one-page PDF without a text layer and routed like a scan |
| CSV | file | fast = raw text, medium = Markdown table, heavy = `Column=value` rows + SQL |
| TSV, XLSX (one unit per sheet), DOCX (paragraphs + native tables) | file or sheet | fast = flattened text, medium = Markdown tables, heavy = row-bound chunks + SQL |
| TXT, MD | file | text chunks |

## 2. Installation

You need Python 3.10 or newer (tested on 3.10 and 3.12) and Tesseract OCR on the `PATH`. No GPU is used.

```bash
git clone https://github.com/adi-codeartist001/TriageIngest.git
cd TriageIngest

sudo apt install tesseract-ocr        # Debian / Ubuntu
sudo dnf install tesseract            # Fedora
brew install tesseract                # macOS
# Windows: install Tesseract (for example the UB Mannheim build) and add it to PATH

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-optional.txt   # optional: fastembed, only for the dense-retrieval experiments
```

For LLM answers, put a Groq key in a `.env` file in the repository root. The file is git-ignored; never commit it.

```bash
GROQ_API_KEY=your_key
# GROQ_API_KEY_2=...            keys from other Groq accounts (quotas are per account and model)
# GROQ_MODEL=openai/gpt-oss-20b override the default model
```

The paper numbers were produced with PyMuPDF 1.28.2, Tesseract 4.1.1 and scikit-learn 1.7.2 on two cores of an Intel Core
i5-12450H. Table detection and timings change between PyMuPDF versions, so pin `pip install "pymupdf==1.28.2"
"pymupdf4llm==1.28.2"` if you want to reproduce them exactly (see `paper/README.md`).

## 3. Quick start

### Live demo

```bash
bash demo.sh
```

Part A routes one 9-page synthetic PDF with 7 scanned pages (`doc2_037.pdf`) at a 60% budget. It prints each page's
features, the router's predicted gain and time, the chosen path and the ingestion time (in our run 5.0 s routed against 12.4 s
for heavy everywhere), then compares fast-only and routed retrieval on sample questions. Part B builds `demo_docs/` (two PDFs,
an XLSX, a DOCX, a PNG, a TXT and a CSV), ingests it at a 100% budget (24 units: 16 heavy, 7 fast, 1 medium) and asks six
questions whose answers sit on a scanned page, a scanned table, the XLSX, the DOCX, the PNG and the TXT. With a key in `.env`
the LLM writes the answers. The first run builds the extraction caches for `data/cal` and `data/test` (a few minutes each).

### Your own documents

```bash
export PYTHONPATH=src:scripts
cp artifacts/router.pkl router.pkl                  # router trained on the synthetic calibration split
python scripts/make_demo_docs.py demo_docs          # sample folder; use any folder of your own instead
python src/rag_ingest.py ingest demo_docs --budget 0.3 --out store
python src/rag_ingest.py query store "In Table T1391, what is the Savings of Shakunagar?" -k 5          # [table store] 9676.2, then the top chunks
python src/rag_ingest.py query store "In Table T1391, what is the Savings of Shakunagar?" --llm         # also generate the answer
```

`ingest` writes `store/chunks.json`, `store/tables.json` and `store/routing.json` (per page: chosen path, predicted heavy gain
and time, actual time, number of chunks). `query` prints the table-store value if a lookup matched, the top-k chunks, and with
`--llm` the answer and whether it is grounded in the retrieved context.

The shipped router learned from synthetic pages, and its time predictions transfer poorly to real documents: on the OHR-Bench
splits its heavy-time ranking reaches a Spearman correlation of only 0.18-0.37 (0.91-0.93 for a router calibrated on real
pages), and its medium-time ranking is negative. For a real collection, calibrate on labelled pages of the same kind, as
`scripts/real_eval.py` does.

## 4. Command-line reference

| Command | What it does |
|---|---|
| `python src/rag_ingest.py train` | fit the router on `data/cal` (builds its extraction cache first if missing) and write `router.pkl` |
| `python src/rag_ingest.py ingest <folder> [--budget 0.3] [--out store]` | detect formats, profile, route under the budget, extract, write the store |
| `python src/rag_ingest.py query <store> "<question>" [-k 5] [--llm]` | hybrid retrieval and SQL lookup, optional LLM answer |
| `python scripts/demo.py [--doc doc2_037.pdf] [--budget 0.6]` | page-by-page routing view of one test document (uses the cache) |
| `python scripts/real_eval.py --inspect "FILE.pdf#3"` | one real page: features, router guess, what each path read, its questions, the ground truth |

| Environment variable | Default | Effect |
|---|---|---|
| `PYTHONPATH=src:scripts` | not set | the modules live in `src/` and `scripts/` (pytest sets this itself) |
| `TRIAGE_OPTS` | empty | comma list of improvement switches ([Section 9](#9-improvement-switches-and-experiment-workflow)), all off by default |
| `TRIAGE_VARIANT` | empty | evaluate `data/<split>/cache_<variant>.pkl` instead of `cache.pkl` |
| `RAG_EMBEDDER` | `lsa` | dense encoder when the dense list is used: `lsa`, `minilm` (sentence-transformers), `fe-minilm`, `fe-bge`, `fe-e5` (fastembed) |
| `GROQ_API_KEY`, `GROQ_API_KEY_2` to `_9`, `GROQ_API_KEYS` | none | Groq keys, read from the environment or `.env` |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | LLM for answers and for the `llmsql` switch |

## 5. Data

### 5.1 Synthetic corpus (`scripts/gen_corpus.py`)

No public mixed corpus marks the exact answer location for every page, so the generator writes one. Every page holds 2-3
"needle" questions whose answer exists only on that page, which makes the effect of each path on each page exactly measurable.
Page kinds are text, digital table, text plus table, chart (bar chart image plus caption), scanned text, scanned table (rendered
with noise, blur, tilt and JPEG compression, about 30% of them at a poor 100 dpi) and CSV. Names, codes and numbers are random,
so retrieval cannot succeed by guessing. It also writes `truth.json` (clean text, table cells, chart values, scan quality) for
the extraction-quality metrics.

| Split | Seed | Content | Used for |
|---|---|---|---|
| `data/cal` | 1 | 30 PDFs + 6 CSVs: 290 units, 682 questions | router training and choosing the fusion, nothing else |
| `data/test` | 2 | 45 PDFs + 9 CSVs: 387 units, 902 questions | single-split results (`RESULTS.md`, `results/tables/`) |
| `data/test3` to `test5` | 3-5 | 45 PDFs + 9 CSVs each: 398, 399 and 421 units | with `test`, the 4-split results: 216 documents, 1,605 units, 3,743 questions |

`data/cal` and `data/test` are in the repository. The other splits are regenerated with
`python scripts/gen_corpus.py data/test3 3 45 9` (and seeds 4, 5). The generator is deterministic: `gen_corpus.py <dir> 2 45 9`
reproduces `data/test` with a byte-identical `manifest.json`.

### 5.2 Real documents: OHR-Bench (`scripts/real_data.py`)

[OHR-Bench](https://huggingface.co/datasets/opendatalab/OHR-Bench) (Zhang et al., ICCV 2025, CC-BY-4.0) has real PDFs from seven
domains (law, finance, news, manuals, textbooks, academic papers, administration) with per-page ground-truth text and
questions. `real_data.py` downloads the ground-truth text (a 160 MB parquet file) and the question file, and keeps only
questions that string matching can check: one evidence page, a numeric or string answer of at most 8 words, evidence in text or
a table, and the answer present in that page's ground-truth text. It picks documents spread over the domains (at most 40 pages
and 12 questions each), fetches only those PDFs from the 1.5 GB archive with HTTP range reads, and splits the documents 50/50
into a calibration half and a test half.

| Split | Built with | Calibration half | Test half | Role |
|---|---|---|---|---|
| dev (`real`) | `--docs 60` (seed 0) | 30 docs, 276 pages, 134 questions | 30 docs, 275 pages (56 without a text layer), 139 questions | tuning allowed, inspected |
| `real2` | `--seed 1 --tag real2 --exclude real` | 30 docs, 249 pages, 139 questions | 30 docs, 286 pages (58), 120 questions | held out, used once |
| `real3` | `--seed 2 --tag real3 --exclude real,real2` | 30 docs, 379 pages, 141 questions | 30 docs, 262 pages (68), 106 questions | held out, used once |

No document appears in two splits. A question counts as found only when a retrieved chunk comes from the right page of the
right file and contains the gold answer (after normalising currency signs, dashes, thousands separators and spacing). The
PDFs and caches are not committed (`data/real*/` is git-ignored); the result files are (`results/real/`).

## 6. Evaluation method

**Main metric: evidence recall@5.** A question is answered when one of the top-5 retrieved chunks contains its evidence, or the
SQL lookup returns the gold value. On synthetic data the evidence is the answer value together with its entity and column
label, matched with number boundaries, so a value that lost its row and column does not count. On real data it is the gold
answer on the right page. The metric measures whether the fact survived extraction and could be retrieved. LLM answer
accuracy is measured separately (Section 7.2).

**Cost.** Wall-clock seconds per page and path, measured once and cached (two processes, CPU only). A routed setup costs the
measured times of the paths it chose plus profiling.

**Setups compared.** Fast, medium and heavy everywhere; a document rule (heavy if more than 15% of a document's pages look like
scans or charts, medium if more than 15% look like tables, otherwise fast); the same learned router at document level (all
pages of a document share one path); random pages at the same budget (one draw per split in the 4-split synthetic run, the
mean of 3 seeds on the single synthetic split and on real data); an oracle that knows each page's true gain and time and spends
the same; on synthetic data also a rule cascade and the off-the-shelf parser `pymupdf4llm`.

**Statistics.** Paired bootstrap over documents (questions from one document are not independent), 95% intervals. A difference
is called significant only if its interval excludes 0. Other metrics: MRR@10, regret against the oracle, router ROC-AUC for
gain and Spearman correlation for time, CER/WER and parse F1 for OCR, TEDS and cell F1 for tables, exact match, F1 and
faithfulness for LLM answers.

**Protocol on real data.** Everything that was tuned was tuned on the dev split. `real2` and `real3` were built before the
improvement work, not inspected, and used once for the final before/after comparison.

## 7. Results

The synthetic headline numbers are 4-split means from `paper/results/`. The single-split tables in `RESULTS.md` agree with
them within about 1.5 points. Intervals for the real-data results come from one bootstrap (2,000 resamples over documents,
`report/build/build_facts.py`), except the OCR parse-F1 intervals, which come from `scripts/ocr_eval.py`. Interval ends can
therefore differ from those in `IMPROVEMENT_LOG.md` by up to about one point.

### 7.1 Synthetic benchmark (4 test splits)

![Recall against ingestion time on the synthetic benchmark: page router, document-level router, random pages, oracle and uniform baselines](report/build/figs/paper_frontier.png)

| Setup | Recall@5 | Time per split (about 400 pages) |
|---|---|---|
| Fast everywhere | 0.653 | 0.2 s |
| Medium everywhere | 0.694 | 7.4 s |
| Heavy everywhere | 0.936 | 162.4 s |
| Rule cascade (fast first, escalate by rules) | 0.936 | 160.8 s |
| Document rule | 0.920 | 156.7 s |
| Page router, 15% budget | 0.750 | 22.5 s |
| Page router, 30% | 0.793 | 41.4 s |
| Page router, 45% | 0.824 | 62.9 s |
| Page router, 70% | 0.876 | 98.2 s |
| Page router, 100% | 0.922 | 141.1 s |

Page router minus each alternative at the same budget (points, 95% interval over 216 documents):

| Budget | vs. random pages | vs. document-level router | vs. oracle |
|---|---|---|---|
| 15% | +5.0 [+3.4, +6.6] | +1.0 [-0.5, +2.4] | -0.7 [-1.9, +0.4] |
| 30% | +6.1 [+4.0, +8.0] | +0.8 [-0.9, +2.6] | -0.9 [-2.1, +0.4] |
| 45% | +5.3 [+3.0, +7.5] | +0.9 [-1.3, +3.3] | -1.8 [-3.5, -0.2] |
| 70% | +4.5 [+2.6, +6.4] | +1.8 [-0.4, +4.1] | -1.6 [-3.1, -0.2] |

The router beats random spending at every budget from 3% to 100% (+2.0 to +6.1 points) and stays within 2 points of the
oracle. Its edge over document-level routing is significant only at the 3% budget (+0.72 [+0.03, +1.41]). The hand-written
cascade matches heavy-everywhere at 1% less time, so the router adds cheaper operating points, not a higher maximum. Router
diagnostics on the test pages (random forest): ROC-AUC 0.988 for heavy gain and 0.979 for medium gain, time Spearman 0.94.
Gradient boosting and ridge reach the same recall at equal cost (within 0.2 points).

Recall@5 by page type, uniform paths:

| Page type | Pages | Fast | Medium | Heavy |
|---|---|---|---|---|
| Text | 562 | 100% | 100% | 100% |
| Digital table | 413 | 83.7% | 91.4% | 91.4% |
| Text + table | 128 | 83.3% | 84.9% | 84.9% |
| CSV | 36 | 22.2% | 100% | 100% |
| Chart | 155 | 0% | 0% | 100% |
| Scanned text | 182 | 0% | 0% | 93.8% |
| Scanned table | 129 | 0% | 0% | 68.2% |

Further synthetic findings:

- **Off-the-shelf parser** (`test` and `test3` splits). `pymupdf4llm` on every page reached 0.891 recall in 697 s; our heavy
  path reached 0.936 in 163 s, and the router matched `pymupdf4llm`'s recall in 113 s.
- **Retrieval is not the bottleneck here** (single `test` split). With heavy extraction fixed, recall@5 is 0.938 for BM25,
  TF-IDF, the graph and their fusion alike; BM25 + TF-IDF + graph ranks best (MRR@10 0.934). Adding LSA (0.914) or MiniLM
  (0.888) lowers MRR, and MiniLM alone finds only 0.379, because the questions hinge on exact names, codes and numbers.
- **Aggregate questions, oracle query** (a separate set of 40 table PDFs and 20 CSVs). On 360 sum, argmax and count questions,
  SQL over the recovered tables answered 100% against 58.1% for a perfect reader over the top-5 chunks. The query is built from
  the gold table, column and operation, so this is an upper bound for a table store, not a working text-to-SQL. The shipped SQL
  store answers point lookups only.

### 7.2 Answer accuracy with an LLM (synthetic test split)

148 questions stratified by page type; Groq `qwen/qwen3.8-27b` at temperature 0; the same prompt, top-5 chunks and SQL value for
every setup. On real documents only a 3-question smoke test was run (`results/real/real/answers.csv`), so no real-data answer
accuracy is reported.

| Setup | Extraction time | Evidence retrieved | Exact match | "Not found" | Hallucinated |
|---|---|---|---|---|---|
| Fast everywhere | 0.2 s | 67.6% | 67.6% | 27.0% | 0.0% |
| Page router, 15% | 22.9 s | 77.0% | 77.0% | 19.6% | 0.0% |
| Page router, 30% | 42.0 s | 79.1% | 78.4% | 18.2% | 0.0% |
| Heavy everywhere | 165.8 s | 92.6% | 93.2% | 4.1% | 0.7% |

Answer accuracy follows evidence recall: when the evidence is retrieved, the model answers correctly 94-98% of the time, so
extraction, not generation, is the bottleneck. With 148 questions per setup, the binomial 95% intervals are about ±4 points
(heavy) to ±8 points (fast) wide.

### 7.3 Extraction quality (synthetic test split)

| Page type | Metric | Fast | Medium | Heavy |
|---|---|---|---|---|
| Scanned text, normal (35 pages) | CER | 1.000 | 1.000 | **0.000** |
| Scanned text, poor 100 dpi (11) | CER | 1.000 | 1.000 | 0.087 |
| Scanned tables, normal (18) | TEDS | 0 | 0 | **0.987** |
| Scanned tables, poor (10) | TEDS | 0 | 0 | 0.000 |
| Digital tables (88) | TEDS | 0 | 0.466 | 0.466 |
| Charts (37) | parse F1 | 0.653 | 0.653 | **0.834** |
| All pages (387) | parse F1 | 0.776 | 0.776 | **0.962** |

A CER of 1.000 means nothing was read. PyMuPDF either rebuilds a digital table perfectly (TEDS 1.0 on 41 of 88 pages) or
misses it (0 on the rest, where the values survive only as plain text). Poor scanned tables are the hard case: OCR garbles the
header and no table is recovered.

### 7.4 Real documents: development split (OHR-Bench, 139 test questions)

![Every setup on the real development split, and recall on pages with and without a text layer](report/build/figs/fig4_real.png)

| Setup | Recall@5 | Time (275 pages) | Pages sent to heavy |
|---|---|---|---|
| Fast everywhere | 0.626 | 0.5 s | 0% |
| Medium everywhere | 0.590 | 23.7 s | 0% |
| Heavy everywhere | 0.698 | 257.7 s | 100% |
| Document rule | 0.698 | 246.0 s | 62.9% |
| Page router, 15% | 0.612 | 48.5 s | 12.7% |
| Page router, 30% | 0.683 | 86.0 s | 22.2% |
| Document-level router, 30% | 0.691 | 87.1 s | 31.6% |
| Random pages, 30% | 0.657 | 92.6 s | 37.2% |
| Oracle, 30% | 0.741 | 21.0 s | 5.1% |

Paired differences: heavy vs. fast +7.2 [-3.7, +20.7]; router at 30% vs. heavy -1.4 [-11.5, +6.5]; router at 30% vs. medium
+9.4 [+1.8, +19.2], the only significant one. What the dev split showed:

- **Real documents are much harder.** Heavy everywhere reaches 0.698 here, against 0.936 on synthetic pages.
- **Heavy only helps on pages without a text layer.** On the 122 questions from text-layer pages, fast and heavy both reach
  0.713. On the 17 questions from the 56 pages without a text layer, fast finds none and heavy finds 10. The router at 30% sent
  53 of those 56 pages to heavy, plus 8 text pages.
- **Most remaining misses are retrieval misses.** Heavy's text contains the answer for 121 of 139 questions, but only 97 are
  retrieved in the top 5; of the 42 misses, 18 are extraction and 24 retrieval.
- **The table store barely matters.** It returned a value for 3 of 139 questions, all wrong. Real questions are not phrased as
  entity-plus-column lookups.
- **Routing signals are weaker.** Heavy-gain AUC is 0.691 (0.988 on synthetic), and the router trained only on synthetic pages
  ranks real page times poorly (Spearman 0.195, against 0.918 for the router calibrated on real pages).
- **Two bugs were found on real pages and fixed.** Table rows with a blank first cell were dropped (and their words lost from
  the page text), and the answer matcher was too strict for formatted multi-word answers. Before the fixes the dev numbers were
  fast 0.597, heavy 0.647 and router at 30% 0.655. Because the fixes came from looking at dev pages, the held-out splits are
  the clean check.

### 7.5 Real documents: held-out splits (`real2` + `real3`, 226 test questions)

| Setup | real2 (120 q) | real3 (106 q) | Pooled recall@5 | Pooled time |
|---|---|---|---|---|
| Fast everywhere | 0.667 | 0.585 | 0.628 | 1.5 s |
| Medium everywhere | 0.692 | 0.547 | 0.624 | 67.0 s |
| Heavy everywhere | 0.717 | 0.660 | 0.690 | 577.1 s |
| Document rule | 0.733 | 0.708 | 0.721 | 546.5 s |
| Page router, 15% | 0.700 | 0.604 | 0.655 | 107.8 s |
| Page router, 30% | 0.717 | 0.651 | 0.686 | 195.3 s |
| Page router, 50% | 0.717 | 0.689 | 0.704 | 278.8 s |
| Document-level router, 30% | 0.725 | 0.642 | 0.686 | 199.2 s |
| Random pages, 30% | 0.675 | 0.601 | 0.640 | 184.1 s |
| Oracle, 30% | 0.767 | 0.736 | 0.752 | 40.9 s |

Pooled paired differences: router at 30% vs. heavy -0.4 [-7.5, +6.0]; heavy vs. fast +6.2 [-2.5, +16.7]; router at 50% vs.
fast +7.5 [+0.8, +15.7], significant. Heavy-gain AUC is 0.779 (real2) and 0.843 (real3). Of heavy's 70 misses, 21 are
extraction and 49 retrieval. The document rule, the document-level router and random pages were not logged per question, so
they have no intervals.

The dev findings repeat. The page router comes within 0.4 points of heavy everywhere (interval -7.5 to +6.0, so not a
significant difference either way) in about a third of its time, but it is not better than document-level routing, and the
simple document rule (0.721, without an interval) scored above the page router at every budget we report, at 95% of heavy's
time.

### 7.6 Improvement experiments

Every change was added behind a switch that is off by default and tuned on the dev split only. Five ablations, covering six
of the ten switches (`headprefix` and `doctitle` were run together), were then run once on the held-out splits; the others
were rejected on dev or not run in the time available.

**Accept rule:** a switch is accepted only if its dev interval excludes 0 for recall (for the retrieval switches, for the hit
rate), recall and time show no significant loss, synthetic results stay unchanged and the tests pass. The rule was written
down before steps 3-5; steps 1-2 were judged by the interval alone. Full details are in `IMPROVEMENT_LOG.md` and
`results/real/heldout_ablations.md`.

| Step | Switch | What it changes | Dev split | Held-out (pooled) | Verdict |
|---|---|---|---|---|---|
| 1 | `guard` | keep a rebuilt table only if it retains at least 90% of the words in its box | 21 pages read differently, no question changed | identical | no effect |
| 2 | `--labels text` | router learns gain from word overlap with the true page text, so pages without questions teach it | router 15%: +6.5 [0.0, +15.7]; AUC 0.688 vs. 0.691 | router 15%: -0.9 [-5.6, +2.6]; router 30%: +2.7 [-0.5, +6.6] | not significant; the dev gain did not repeat |
| 3 | `headprefix`, `doctitle` | write the page heading and document title in front of every chunk | hit@5 +0.7 [-1.1, +2.4]; hit@10 +1.8 [+0.4, +3.3]; recall router 30% 0.0 [-2.7, +2.8] | hit@5 +1.8 [+0.2, +3.6]; recall heavy +2.2 [+0.4, +4.7], router 30% +1.8 [+0.4, +3.6], router 50% +2.2 [+0.5, +4.2] | exploratory gain, not accepted |
| 3 | `caption` | add a "Table N" line found below a table to its context | hit@5 0 [0, 0] | identical | no effect |
| 3b | dense list via fastembed (MiniLM, bge-small, e5-small) | add a neural dense list to the fusion | hit@5 +0.7 / -0.7 / +2.2, all not significant; about 8 min of CPU embedding | not run | inconclusive |
| 4 | `ocrpsm3` | Tesseract `--psm 3` instead of `--psm 6` on scans | parse F1 0.533 to 0.624, +9.1 [+2.8, +12.6]; recall not significant | parse F1 +7.4 [+0.5, +14.7] (real3), +5.1 [-1.2, +8.7] (real2); recall router 30% +1.8 [0.0, +4.0] at +12% time | better OCR text, no recall gain |
| 4 | `ocr300`, `deskew` | 300 dpi scans; rotate up to 3 degrees | parse F1 -0.1 [-2.4, +2.6] and +0.3 [-0.5, +1.6] | not run | rejected |
| 5 | `llmsql` | when the rule lookup fails, the LLM writes one read-only SELECT | SQL answered 2 of 139 questions (both already found through chunks); recall unchanged | not run | no effect |

![Change in end-to-end recall for each improvement, development split and pooled held-out splits](report/build/figs/fig4_improve.png)

No switch passed, so nothing was accepted and the default pipeline is unchanged. The one held-out recall gain comes from
`headprefix` + `doctitle` (about +2 points pooled). It is not accepted: on dev its hit@5 and recall intervals included 0 (only
hit@10, one of 16 retrieval comparisons, excluded 0), each held-out split alone has a lower bound of 0, it was one of several
ablations examined, and it changes the synthetic results (fast-everywhere recall 0.657 to 0.680). It is therefore reported as
exploratory. `ocrpsm3` reads real scans better (parse F1 significant on dev and on real3) but does not raise recall
significantly, and it lowered synthetic scan answers (139 to 135 of 167).

### 7.7 What the results support

Supported by the measurements:

- Page-level routing gives a working accuracy-for-time dial: 85% of heavy's recall in about a quarter of its time on synthetic
  data, and recall not significantly different from heavy's in about a third of its time on held-out real data.
- It beats spending the same budget on random pages (synthetic: significant at every budget; real: higher, without intervals).
- On synthetic data extraction limits accuracy, and LLM answers follow evidence recall. On real data most misses are retrieval
  misses (24 of 42 on dev, 49 of 70 held-out).

Not supported:

- That page-level routing beats document-level routing (on synthetic data significant only at the 3% budget; equal on
  held-out real data).
- That routing is better or worse than heavy everywhere on real documents (intervals include 0).
- That dense embeddings, LLM text-to-SQL or the OCR settings improve end-to-end recall.

## 8. Reproducing the results

Run everything from the repository root after `export PYTHONPATH=src:scripts`.

**Synthetic, single split** (`RESULTS.md`, `results/tables/`):

```bash
python scripts/run_bench.py      # first run reads every page with all 3 paths and caches it (a few minutes), then about 80 s
mv results.csv per_kind.csv kind_truth.csv results/tables/   # meta.json stays in the root; cost_report.py reads it there
python scripts/cost_report.py                                # regret, seconds per 1,000 pages, share of pages per path
python scripts/extraction_quality.py                         # CER / WER / TEDS / cell F1 / parse F1 (a few minutes, re-runs OCR)
python scripts/answer_eval.py --n 150 --configs uniform_heavy,uniform_fast,page_learned@30,page_learned@15   # needs a Groq key
pip install sentence-transformers && python scripts/embed_compare.py   # MiniLM vs. LSA (downloads the model)
(cd results/tables && python ../../scripts/plot.py && mv pareto.png by_kind.png ../figures/)
```

**Synthetic, 4 splits with intervals** (`paper/results/`, the numbers in Section 7.1):

```bash
pip install "pymupdf==1.28.2" "pymupdf4llm==1.28.2"
for s in 3 4 5; do python scripts/gen_corpus.py data/test$s $s 45 9; done
export PYTHONPATH=src:scripts:paper
for s in cal test test3 test4 test5; do python paper/extract_resumable.py $s 100000; done
for s in test test3 test4 test5; do python paper/experiments.py run $s 100000; done
python paper/experiments.py summarize && python paper/analysis.py
python paper/baseline_resumable.py test 100000 && python paper/baseline_resumable.py test3 100000   # pymupdf4llm baseline
python scripts/ablate.py && python scripts/agg_eval.py     # retriever ablation, aggregate (oracle) SQL test; write to the current folder
```

**Real documents** (`results/real/<tag>/`: `report.md`, `summary.csv`, `pages.csv`, `questions.csv`, `answers.csv` with `--llm`):

```bash
python scripts/real_data.py ohr --docs 60                                   # dev split -> data/real_cal, data/real_test
python scripts/real_eval.py                                                 # first run 10-30 min (all 3 paths on every page), then cached
python scripts/real_data.py ohr --docs 60 --seed 1 --tag real2 --exclude real
python scripts/real_data.py ohr --docs 60 --seed 2 --tag real3 --exclude real,real2
python scripts/real_eval.py --tag real2 && python scripts/real_eval.py --tag real3
python scripts/real_eval.py --llm --n 60                                    # optional: LLM answers for 60 questions per setup
```

`real_eval.py` compares two routers: one trained on the real calibration half, and the synthetic-only router from
`artifacts/router.pkl`, so you can see whether the synthetic router transfers. After a change to table extraction, update a
cache without redoing the OCR with `python scripts/refresh_cache.py real_cal real_test` (add `--dry-run` to only count the
pages that would change).

## 9. Improvement switches and experiment workflow

| Switch | Acts on | Effect | Build or run with |
|---|---|---|---|
| `guard` | extraction, digital pages | keep a rebuilt table only if it retains at least 90% of the words in its box, otherwise plain text | `refresh_cache.py ... --variant guard --opts guard --scope digital` |
| `caption` | extraction, digital pages | add a "Table N / Figure N" line directly below a table to its context | `--variant caption --opts caption --scope digital` |
| `headprefix` | index | write the page's first 8 words in front of the page's other chunks | `real_eval.py --opts headprefix` |
| `doctitle` | index | write the first 8 words of the document's first page in front of every chunk | `real_eval.py --opts headprefix,doctitle` |
| `ocr300` | extraction, scans | render scans at 300 dpi instead of 200 | `--variant ocr300 --opts ocr300 --scope scan` |
| `deskew` | extraction, scans | rotate by the angle (within 3 degrees) that makes text rows sharpest | `--variant deskew --opts deskew --scope scan` |
| `ocrpsm3` | extraction, scans | Tesseract `--psm 3` instead of `--psm 6` for the full-page read | `--variant ocrpsm3 --opts ocrpsm3 --scope scan`, then `scripts/ocr_eval.py` |
| `llmsql` | query | if the rule-based lookup finds nothing, the LLM writes one read-only SELECT over the 3 most relevant tables | `real_eval.py --opts llmsql` (needs a Groq key) |
| `--labels text` | router training | learn gain from word-F1 against the true page text instead of question hits | `real_eval.py --labels text` |
| `--dense fe-minilm` (`fe-bge`, `fe-e5`) | index | add a fastembed (ONNX) dense list to the fusion | `real_eval.py --dense fe-minilm` |

Switches named in `TRIAGE_OPTS` (or `--opts`) are read by `src/pipeline.py`. Extraction switches need a variant cache; index
and query switches act on the existing cache. A typical round for an extraction switch, here `guard`:

```bash
python scripts/refresh_cache.py real_cal real_test --variant guard --opts guard --scope digital   # re-reads only pages in scope; --seconds N makes it resumable
python scripts/real_eval.py --variant guard                                                      # -> results/real/real_guard/
python scripts/compare_runs.py results/real/real results/real/real_guard                         # recall change with paired-bootstrap interval, time, regret
TRIAGE_OPTS=guard python scripts/synth_check.py                                                  # synthetic regression check: expect 256 extractions, 0 differences
```

For an index switch, a retrieval-only check holds the extraction fixed (heavy everywhere), and the held-out report collects
every declared ablation at the end:

```bash
python scripts/retrieval_eval.py --name base
python scripts/retrieval_eval.py --name headprefix --opts headprefix
python scripts/retrieval_eval.py --compare base headprefix        # paired bootstrap of hit@1/3/5/10 and MRR
python scripts/heldout_report.py                                  # -> results/real/heldout_ablations.md / .csv
```

## 10. Repository layout

| Path | Contents |
|---|---|
| `src/pipeline.py` | format detection, profiler, the three paths, OCR and table recovery, hybrid index, SQL store, switches |
| `src/router.py` | random-forest gain and time predictor, greedy budget planner, random planner |
| `src/generate.py` | Groq client (cache, key rotation), prompt, EM / F1 / faithfulness, `llmsql` hook |
| `src/rag_ingest.py` | command-line tool: `train`, `ingest`, `query` |
| `scripts/gen_corpus.py` | synthetic corpus, questions and ground truth |
| `scripts/run_bench.py` | calibrate on `cal`, evaluate every setup on `test` |
| `scripts/real_data.py`, `scripts/real_eval.py` | OHR-Bench loader and real-document evaluation |
| `scripts/refresh_cache.py`, `compare_runs.py`, `retrieval_eval.py`, `ocr_eval.py`, `synth_check.py`, `heldout_report.py` | experiment tooling: variant caches, paired bootstrap, retrieval-only and OCR-only checks, synthetic regression check, held-out report |
| `scripts/answer_eval.py`, `extraction_quality.py`, `embed_compare.py`, `cost_report.py` | LLM answers, CER / TEDS / parse F1, MiniLM vs. LSA, cost and regret |
| `scripts/ablate.py`, `agg_eval.py`, `baselines.py`, `multiseed.py`, `frontier.py`, `plot.py`, `plot2.py`, `linepx_check.py` | retriever ablation, aggregate SQL test, `pymupdf4llm` baseline, multi-split study, frontier, figures, line-removal check |
| `scripts/demo.py`, `scripts/make_demo_docs.py`, `demo.sh` | live demo |
| `tests/` | pytest suite (37 tests) |
| `artifacts/router.pkl` | router trained on `data/cal` |
| `data/cal`, `data/test` | synthetic calibration and test splits (PDFs, CSVs, `manifest.json`, `test/truth.json`) |
| `results/tables/`, `results/figures/`, `meta.json` | single-split synthetic results. `multiseed*.csv`, `bootstrap_ci.csv`, `frontier.csv`, `ablation.csv`, `agg_results.json` and `baseline_pymupdf4llm.csv` in `results/tables/` come from an older environment; quote `paper/results/` instead |
| `results/real/` | real-document runs: `real` (dev), `real2`, `real3` (held-out), `<tag>_<switch>` ablations, `heldout_ablations.md` |
| `results/retrieval/`, `results/llm/` | retrieval-only runs per question; LLM answers and response caches |
| `paper/` | IEEE and ACL papers, Word versions, slides, and the 4-split experiment scripts and results (`paper/results/`) |
| `report/` | B.Tech project report and its build sources |
| `RESULTS.md`, `IMPROVEMENT_LOG.md` | result tables and the step-by-step improvement log |
| `PROJECT_GUIDE.md`, `reports/REPORT_CH5_CH6.md` | older notes with numbers from an earlier environment |

## 11. Tests

```bash
pytest tests -q     # 36 passed, 1 xfailed (35 passed and 1 skipped when the optional fastembed is not installed)
```

The tests cover chunking, the planner's budget and monotonicity, number-boundary evidence matching, the SQL lookup, OCR table
recovery, graph hub pruning, the profiler (text vs. scan), the command-line tool on a mixed folder, every input format, the LLM
client's cache and key fallback (with a fake client, no network), the real-data matcher and question selection, the
blank-first-cell table fix, and every improvement switch. The expected failure is a known limitation: grid-line removal also
erases strokes of fonts larger than about 18 pt, and the setting that fixes it lowers scanned-table recall.

## 12. Limitations

- **Data.** The synthetic corpus comes from one generator, so its results may reflect the generator. The real data is one
  benchmark (OHR-Bench) restricted to questions that string matching can check.
- **Metric.** Evidence recall@5 is the main metric. LLM answer accuracy was measured on 148 synthetic questions per setup;
  on real documents only a 3-question smoke test was run.
- **Calibration.** The router needs labelled calibration pages from the same kind of collection; the synthetic router does not
  transfer to real page times. It was trained on PDF and CSV units only, so other formats rely on their features.
- **Charts and tables.** There is no vision model for charts (OCR and caption only). The SQL store answers point lookups only,
  and the aggregate test uses oracle queries. Poor 100 dpi scanned tables are not recovered.
- **Cost.** Times are wall-clock seconds on one CPU (two processes), assembled from cached per-page timings, and they depend on
  the PyMuPDF version.
- **Statistics.** The real test sets are small (139 dev and 226 held-out questions), so intervals are wide.

## 13. Papers, report and slides

| Document | File |
|---|---|
| IEEE-format paper (16 pages; synthetic, real dev and held-out results) | [`paper/ieee/Rag_Ingestion.pdf`](paper/ieee/Rag_Ingestion.pdf), LaTeX and Overleaf zip in `paper/ieee/` |
| ACL-format paper (11 pages; synthetic results) | [`paper/acl/TriageIngest_ACL.pdf`](paper/acl/TriageIngest_ACL.pdf) |
| Word versions (6 and 15 pages; synthetic results) | [`paper/TriageIngest_Research_Paper.pdf`](paper/TriageIngest_Research_Paper.pdf), [`paper/TriageIngest_Research_Paper_Extended.pdf`](paper/TriageIngest_Research_Paper_Extended.pdf) |
| B.Tech project report (33 pages) | [`report/TriageIngest_Project_Report.pdf`](report/TriageIngest_Project_Report.pdf) |
| Review slides (14 slides; synthetic results) | [`paper/TriageIngest_Presentation.pdf`](paper/TriageIngest_Presentation.pdf) |
| Result tables | [`RESULTS.md`](RESULTS.md), [`IMPROVEMENT_LOG.md`](IMPROVEMENT_LOG.md), [`results/real/heldout_ablations.md`](results/real/heldout_ablations.md) |

## 14. Team, credits and citation

**Team:** Aditya Jain, Aditya Srivastava, Aekta Goley, Aastha Yadav. Department of Computer Engineering and Applications, GLA
University, Mathura, Uttar Pradesh, India.

**Built on:** [PyMuPDF](https://pymupdf.readthedocs.io/), [Tesseract](https://github.com/tesseract-ocr/tesseract),
[scikit-learn](https://scikit-learn.org/), [rank-bm25](https://github.com/dorianbrown/rank_bm25), [Groq](https://groq.com/) for
LLM inference, and [OHR-Bench](https://github.com/opendatalab/OHR-Bench) for the real documents.

```bibtex
@misc{triageingest2026,
  title        = {TriageIngest: Efficient Heterogeneous Data Ingestion for Retrieval-Augmented Generation},
  author       = {Jain, Aditya and Srivastava, Aditya and Goley, Aekta and Yadav, Aastha},
  year         = {2026},
  howpublished = {\url{https://github.com/adi-codeartist001/TriageIngest}},
  note         = {B.Tech project, Department of Computer Engineering and Applications, GLA University, Mathura}
}
```

If you use the real-document part, please also cite OHR-Bench: J. Zhang et al., "OCR Hinders RAG: Evaluating the Cascading
Impact of OCR on Retrieval-Augmented Generation," ICCV 2025 ([arXiv:2412.02592](https://arxiv.org/abs/2412.02592)).

**License.** No license file has been added to this repository yet. The OHR-Bench data (CC-BY-4.0) is not stored here;
`scripts/real_data.py` downloads it.
