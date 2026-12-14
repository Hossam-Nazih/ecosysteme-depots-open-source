# Écosystème de dépôts open source

**Projet fil rouge, Data Mining (5IIR DDSI G1, EMSI 2026-2027), Équipe 10: NAZIH Hossam & SABBAR Ziyad**
Supervised by Pr. Hiba El Balbali.

> **Problématique:** which technologies are used together in an open-source ecosystem, and can we
> distinguish families of projects? The data comes from a quota-limited API, so the collection must be planned.

We study the **Python machine-learning / data-science ecosystem on GitHub**: repositories with the topic
`machine-learning`, `deep-learning` or `data-science`, main language Python, at least 100 stars, not forks or archived.

## Results in one table

| Step | Result |
|---|---|
| 1. Collection | **6,017 repositories** for **414 API requests** (108 search + 306 GraphQL), under 10% of one hour of quota |
| 2. Cleaning | **3,713 repositories** kept, each with a clean set of technologies (libraries, tools, languages) |
| 3. Exploration | numpy in 70% of projects; PyTorch overtook TensorFlow in 2018 |
| 4. Association rules | **3,425 rules**, **6 technology stacks**; strongest rule between different tools: `uvicorn ⇒ fastapi` (lift 22.9) |
| 5. Clustering | **6 stable families of projects** (K-Means, k chosen by stability), consistent with the stacks |

📄 The full report is delivered separately and is not part of the Git repository.
🛠 Every technical decision, with numbers: **`docs/PROCESS.md`**.

## How it works

```text
GitHub Search API (star-range slicing)      -> list of repositories          \
GitHub GraphQL API (20 repos per request)   -> languages, root files, deps    }  data/raw/github.db (SQLite)
                                                                            /
src/clean.py   -> parse dependency files, normalise names, filter noise     -> data/processed/*.csv
notebooks/03   -> exploration (EDA), figures
notebooks/04   -> Apriori and FP-Growth association rules, substitutes, technology network (Louvain)
notebooks/05   -> TF-IDF + SVD + K-Means families, Ward check, t-SNE map
```

| File | Role |
|---|---|
| `src/config.py` | scope of the study (topics, language, min stars) and API constants |
| `src/github_client.py` | quota-aware client: waits for resets, retries secondary limits and 5xx, stops on permission errors, switches tokens, logs every call |
| `src/collect.py` | step 1: `search` (phase A), `details` (phase B), `status` |
| `src/clean.py` | step 2: parsers for 5 dependency-file formats, aliases, filters |
| `src/build_*_notebook.py` | regenerate notebooks 03, 04 and 05 from code |
| `notebooks/0*.ipynb` | steps 3-5, **already executed** (results visible without running) |
| `tests/` | unit tests (quota logic and parsers) |
| `data/raw/github.db` | raw collected data (19 MB, not versioned on Git; only step 2 and notebook 03 need it) |
| `data/processed/` | clean tables: repos, baskets, rules, stacks, families |
| `reports/figures/` | all figures |

## Setup (Windows / PowerShell)

Requires Python 3.10+ (developed with 3.11).

```powershell
cd "path\to\project datamining"
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --user --name datamining-github --display-name "Python (datamining-github)"
```

The last line registers the project's environment as a Jupyter kernel, so the notebooks can be opened from
**Anaconda Jupyter** or **VS Code** (Jupyter extension). Choose the kernel **"Python (datamining-github)"**.

### GitHub token (only needed to collect new data)

1. GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained**, *public repositories, read-only*.
2. Copy `.env.example` to `.env` and paste **your own** token: `GITHUB_TOKEN=github_pat_...`
   Two tokens, comma separated in `GITHUB_TOKENS=`, double the hourly quota.
3. **Never share or commit `.env`.**

## Run

The clean tables in `data/processed/` are included, so **notebooks `04_association_rules` and `05_clustering` run directly**.
Notebook `03_eda` also reads `data/raw/github.db`, which is not on Git: its results are already visible in the notebook, and
running it again requires a new collection (below). Order: `03_eda` → `04_association_rules` → `05_clustering`.

Full pipeline from scratch:

```powershell
.\.venv\Scripts\python src\collect.py status     # quota + progress (free call)
.\.venv\Scripts\python src\collect.py search     # phase A: list repositories   (~15 min)
.\.venv\Scripts\python src\collect.py details    # phase B: GraphQL details     (~40 min)
.\.venv\Scripts\python src\clean.py              # step 2
# then run notebooks 03, 04, 05
```

- Add `--limit 20` to `search` or `details` for a quick test.
- **Resuming:** everything is saved in SQLite as it arrives. After a crash or Ctrl+C, rerun the same command and it continues where it stopped.
- **Fresh collection:** delete `data/raw/github.db` (and `data/processed/*`) before running `search` again.

## Tests

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

- `test_github_client.py`: the retry/wait decision for every kind of GitHub error (primary limit, secondary limit, `Retry-After`, server errors). In particular, **a 403 that is a permission error is not retried**.
- `test_clean.py`: the dependency-file parsers and name normalisation. Each bug found during the project (extras names read as packages, conda channels read as dependencies, `librosa` dropped by a `lib*` rule, NaN descriptions) has a test so it cannot come back.

## Main analysis choices

These are choices, justified in `docs/PROCESS.md` and the report. Changing them changes the results.

| Choice | Value | Why |
|---|---|---|
| Ecosystem | Python ML/DS, ≥ 100 stars | dependencies are readable in text files; removes toy repos |
| Sub-dependencies, conda system libs | removed (~150 names) | they are installed automatically, not chosen; they create trivial rules |
| Frozen environments (`pip freeze`) and baskets > p99 | excluded from mining | they list a whole PC, not a project's choices |
| Items | technologies used by ≥ 1% of projects | rarer ones cannot produce reliable rules |
| Rules | FP-Growth (same itemsets as Apriori), support ≥ 2%, confidence ≥ 0.5, lift ≥ 1.5, max 4 items, redundancy pruning | readable, reliable, non-trivial rules |
| Clustering | ≤ 5 projects per owner; TF-IDF + SVD(50) + K-Means; k = largest stable k (ARI ≥ 0.95) → 6 | avoids author bias; silhouette alone was flat and pointed to unstable k |

## Troubleshooting

| Problem | Fix |
|---|---|
| `authenticated: False` in `status` | `.env` is missing or has no `GITHUB_TOKEN=` line |
| `PermissionError: 403 ...` | the token lacks permissions (this is not a rate limit; waiting won't help) |
| "all tokens exhausted, sleeping..." | normal: the hourly quota is used up; the script waits and continues by itself |
| `ModuleNotFoundError` in a notebook | wrong kernel: select "Python (datamining-github)" |
| `FileNotFoundError` in notebook 04 or 05 | run the previous notebook first |

## Limits

- Only popular repositories (≥ 100 stars): recent projects are under-represented.
- 29% of repositories have no dependency file at their root, so the study leans towards packaged projects.
- Association rules describe co-occurrence, not causation.
- Families overlap (silhouette ≈ 0.13): they are tendencies, not strict categories.

## Team

- **NAZIH Hossam:** collection pipeline (GraphQL batching, star slicing), cleaning, analysis notebooks, report.
- **SABBAR Ziyad:** language-only baseline pipeline ([`github-ecosystem-miner`](https://github.com/SABBAR-ZIYAD/github-ecosystem-miner)). It is the source of this README's structure, the unit-test approach, and the distinction between permission errors and rate limits in the GitHub client.
