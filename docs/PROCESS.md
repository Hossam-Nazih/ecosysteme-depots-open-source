# Project log: Écosystème de dépôts open source

Équipe 10: NAZIH Hossam & SABBAR Ziyad. Module Data Mining, 5IIR DDSI G1, Pr. H. El Balbali.

**Problématique:** Which technologies are used together in an open source ecosystem, and can we distinguish families of projects? The data comes from a quota-limited API, so the collection has to be planned.

This file records **what** we did at each step, **how**, and **why**. It's the backbone of the final report.

---

## Step 0: Scope and environment

### 0.1 Ecosystem choice
**Python data science / machine learning repositories** on GitHub:
- topic `machine-learning`, `deep-learning` or `data-science`
- main language `Python`
- at least **100 stars**, and not a fork or archived

**Why this ecosystem**
- Python projects declare their technologies in plain-text files (`requirements.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`, `environment.yml`), so "technologies used together" can be measured directly.
- It's large (thousands of repos) and diverse (DL frameworks, classic ML, NLP, vision, MLOps, web APIs, notebooks), so families of projects should exist.
- The 100-star threshold removes toy and homework repos. **This is a sampling bias** (we study the *visible* part of the ecosystem) that we must state in the report.

All of these parameters are in `src/config.py`, so you can change the topics or the threshold there.

### 0.2 Folder structure
```
project datamining/
├── src/
│   ├── config.py          # scope + API constants
│   ├── github_client.py   # quota-aware HTTP client
│   └── collect.py         # Step 1: collection (phase A search, phase B details)
├── data/raw/github.db     # SQLite: everything collected (not versioned)
├── data/processed/        # cleaned tables (Step 2)
├── notebooks/             # EDA, association rules, clustering (Steps 3-5)
├── reports/figures/       # figures for the report
├── docs/PROCESS.md        # this file
├── requirements.txt
└── .env                   # your GitHub token (secret, never share it)
```

### 0.3 Environment
- A Python 3.11 **virtual environment** in `.venv` isolates the project's libraries.
- `pip install -r requirements.txt` installs requests, python-dotenv, tqdm, pandas, numpy, mlxtend, scikit-learn, scipy, networkx, matplotlib and seaborn.
- **Jupyter comes from Anaconda.** The venv is registered as a Jupyter kernel named **"Python (datamining-github)"**. In Anaconda's Jupyter, pick that kernel so notebooks use the project's libraries.

Commands, for reference or for Ziyad to reproduce:
```powershell
cd "C:\5IIR\project datamining"
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --user --name datamining-github --display-name "Python (datamining-github)"
```

---

## Step 1: Quota-aware collection

### 1.1 The constraint (put this table in the report)
| GitHub API | Quota (with token) | Without token |
|---|---|---|
| REST core | 5,000 req / hour | 60 / hour |
| REST search | 30 req / minute, **max 1,000 results per query** | 10 / minute |
| GraphQL | 5,000 points / hour | not allowed |

### 1.2 Strategy: two phases

**Phase A: list the repositories (Search API)**
- One search per topic, for example: `topic:machine-learning language:Python stars:>=100 archived:false`.
- **Problem:** such a query matches several thousand repos, but GitHub returns only the first 1,000.
- **Solution: recursive slicing on stars.** If a query has more than 1,000 results, it's split into two star ranges (e.g. `stars:100..400` and `stars:401..*`), and each half is split again until every slice has 1,000 or fewer results. Then every page of every slice is downloaded (100 repos per page).
- The three topics overlap, so repos are **deduplicated** by `full_name`. The column `found_by_topic` keeps which topics found each repo.

**Phase B: technologies of each repo (GraphQL API)**
For each repo we need its languages, the files at its root (to detect Docker, Makefile, CI, etc.), its CI workflows, and the contents of five dependency files.
- **With REST** this is about 8 calls per repo, so 5,000 repos means about 40,000 calls, or **8 hours** of quota.
- **With GraphQL** one query can ask for everything for **20 repos at once** (one alias per repo). 5,000 repos means about 250 queries, which takes **a few minutes** and a small part of one hour's budget.
- This is the key planning decision of the project. Justify it in the report with these numbers.

### 1.3 How the client respects the quotas (`src/github_client.py`)
1. After **every** call it reads the remaining budget and reset time (REST headers `X-RateLimit-Remaining` and `X-RateLimit-Reset`; GraphQL field `rateLimit { cost remaining resetAt }`).
2. When a budget reaches 0, it **sleeps until the reset time**. If two tokens are configured (Hossam's and Ziyad's), it **switches to the other token** first.
3. Search calls are spaced at least **2.1 s** apart, which stays under 30/min.
4. Transient errors are retried with exponential backoff: 5xx, network errors, and secondary rate limits (`Retry-After`). If a GraphQL query is too heavy and times out (502), the batch size is **halved** automatically and then restored.
5. Every call is logged in the `api_log` table: timestamp, endpoint, status, remaining quota, cost. This gives **real numbers** for the report, such as total calls, points used, and total duration.

### 1.4 Resumability
Everything is written to SQLite (`data/raw/github.db`) as it arrives:
- `repos`: one row per repository (metadata)
- `repo_details`: languages, root files, workflows, raw dependency-file texts
- `search_slices`: finished slices are skipped when rerunning
- `api_log`: every API call

If the script stops (Ctrl+C, network, PC sleep), **rerun the same command** and it continues where it stopped.

### 1.5 Commands
```powershell
cd "C:\5IIR\project datamining"
.\.venv\Scripts\python src\collect.py status     # quota + progress
.\.venv\Scripts\python src\collect.py search     # Phase A
.\.venv\Scripts\python src\collect.py details    # Phase B (needs a token)
```
Add `--limit 20` to any phase for a quick test.

### 1.6 Smoke test (2026-11-02, anonymous, `--limit 5`)
Size of the ecosystem as reported by the Search API (stars >= 100, Python, not archived):

| topic | repositories | needed splitting? |
|---|---|---|
| machine-learning | 2,848 | yes (100..175 / 176..250 / ...) |
| deep-learning | 4,017 | yes |
| data-science | 587 | no |

- The topics overlap, so we expect about **5,000 to 6,500 unique repositories**.
- The star slicing worked: for example, `stars:>=100` (2,848 results) was split into `100..400`, then `100..250`, then `100..175` (827 results, fetchable).
- 13 search calls used the whole anonymous budget of 10/min. The client paused and continued by itself.
- **Noise already visible:** `Asabeneh/30-Days-Of-Python` (a tutorial) and `SimplifyJobs/Summer2027-Internships` (a list) are not software projects. Step 2 must filter such repos (e.g. no dependency file, "awesome"/"tutorial"/"list" in the name or description).
- The test database was deleted afterward so the real collection starts clean.

### 1.7 Raw data is stored, not parsed
In Step 1 we store the **raw text** of the dependency files. Turning `requirements.txt` into a clean list of package names happens in **Step 2** (cleaning), so the raw data stays reproducible and the parsing rules can change without calling the API again.

### 1.8 Real run (2026-11-02, authenticated)
- **Phase A:** **6,017 unique repositories** (machine-learning ∪ deep-learning ∪ data-science, stars >= 100). The star slicing split each big topic into slices of 1,000 or fewer, e.g. `100..137`, `138..175`, `176..250`, `251..400`, `401..1002`...
- **Phase B:** GraphQL, 20 repos per query, about 2 repos/s. That's about 50 minutes, limited by response time (each query returns file contents) and not by quota.

---

## Step 2: Cleaning and building the transactions (`src/clean.py`)

**Goal:** turn raw GitHub data into **one set of technologies per repository** (a "basket" or transaction) and remove repos that are not software projects.

### 2.1 Where a "technology" comes from
| kind | source | example |
|---|---|---|
| `package` | dependency files: requirements.txt, pyproject.toml, setup.py, setup.cfg, environment.yml | `torch`, `pandas`, `fastapi` |
| `tooling` | files at the repo root | `Dockerfile` → `docker`, `.github/workflows` → `github-actions`, `poetry.lock` → `poetry` |
| `language` | secondary language, at least 5% of the code (Python excluded, since every repo has it) | `lang:C++`, `lang:Jupyter Notebook`, `lang:CUDA` |

### 2.2 Parsing each file format
- **requirements.txt**: one requirement per line. We keep the name before the version (`torch>=2.0` → `torch`), ignore comments and options (`-r`, `--index-url`), and read `#egg=name` for git installs.
- **pyproject.toml**: parsed with `tomllib`. We read `[project] dependencies`, `optional-dependencies`, PEP 735 `dependency-groups`, and Poetry tables.
- **setup.py**: this is code, not data, so we only read **literal lists** in `install_requires`, `extras_require` and `tests_require`. Dict keys like `"dev":` are skipped.
- **setup.cfg**: `configparser`, sections `[options] install_requires` and `[options.extras_require]`.
- **environment.yml**: only the `dependencies:` block (not `channels:`), including the `pip:` sub-list. `pytorch::pytorch=2.0` → `pytorch`.
- Each parser was unit-tested on tricky inputs. The tests caught and fixed two bugs: extras names read as packages, and conda channels read as packages.

### 2.3 Normalizing names
1. **PEP 503:** lowercase, and `_` and `.` become `-` (`Scikit_Learn` = `scikit-learn`).
2. **Aliases:** different distributions of the same technology are merged: `sklearn`→`scikit-learn`, `pytorch`→`torch`, `tensorflow-gpu`/`tf-nightly`→`tensorflow`, `opencv-python(-headless)`→`opencv`, `pytorch-lightning`→`lightning`, and so on.
3. **Dropped:** things that aren't technologies, like `python`, `pip`, `setuptools`, `wheel`, CUDA runtime libraries (`nvidia-*`, `cudatoolkit`) and low-level conda system libraries.
4. Each basket is a **set**, so a technology counts once per repo even if it appears in several files.

### 2.4 Successive filters (counts go in `cleaning_report.json`)
1. Repo not found or in error during Phase B.
2. **Resource repos** (lists, courses, books): `awesome`, `tutorial`, `course`, `roadmap`, `interview`, `internship`, `cheatsheet`, `30 days`... in the name or description.
3. **No dependency file**, so there are no technologies to mine.
4. **Fewer than 2 packages**: a basket with 1 item can't produce association rules.

### 2.5 Outputs (`data/processed/`)
- `repos.csv`: metadata and flags (`is_resource`, `has_dep_file`, `n_packages`, `n_techs`, `kept`)
- `repo_tech.csv`: long table `(full_name, tech, kind, source)`, i.e. the transactions
- `tech_counts.csv`: number of repos per technology, used to review aliases
- `cleaning_report.json`: how many repos each filter removed

### 2.6 Incidents during the run (and fixes)
- **Phase B crashed at 97% (5,830/6,017).** GitHub answered one heavy query with HTTP 200 but an empty body. Fix: a non-JSON body is now treated like a timeout (batch halved, then retried). Thanks to resumability, the rerun only fetched the 187 remaining repos.
- **First cleaning run crashed.** Missing files and empty descriptions are `NaN` (a float) in pandas, and `NaN` counts as true. Fix: explicit `isinstance(x, str)` checks.

**Final cost of the collection:** 108 search calls + 306 GraphQL queries (303 points) for 6,017 repos. That's under 10% of one hour's quota, which validates the GraphQL batching choice.

### 2.7 Transitive dependencies (a cleaning decision to justify in the report)
The first top-80 list contained `urllib3`, `idna`, `cycler`, `kiwisolver`, `pyparsing`, `markupsafe`, `python-dateutil`...
- These are **sub-dependencies** installed automatically (e.g. `matplotlib` → `cycler`, `kiwisolver`; `requests` → `urllib3`, `idna`). They show up because many `requirements.txt` files are `pip freeze` dumps of a whole environment.
- If kept, they would produce **trivial rules** with very high lift, like `{matplotlib} → {cycler}`, which say nothing about developers' choices.
- **Decision:** drop a list of about 100 known transitive packages (`TRANSITIVE` in `clean.py`).
- We kept packages that are often chosen on purpose even though they're also sub-dependencies: `networkx`, `jinja2`, `joblib`, `huggingface-hub`, `protobuf`, `grpcio`, `werkzeug`.

### 2.8 Results (`cleaning_report.json`)
| Stage | Repos |
|---|---|
| Collected | 6,017 |
| − lists, tutorials, courses | −203 |
| − no dependency file | −1,771 |
| − fewer than 2 packages | −330 |
| **Kept** | **3,713** |

- **7,722 distinct technologies**, with a very long tail: only 292 are used by at least 1% of repos, 156 by at least 2%, and 64 by at least 5%. So association rules need a minimum support, around 1–2%.
- **Technologies per repo:** median 13, mean 20.7, maximum 350. The very large baskets are frozen environments, to check in EDA.
- **Most common:** `numpy` (70%), `torch` (46%), `github-actions` (44%), `scipy` (41%), `matplotlib` (40%), `tqdm`, `pandas`, `scikit-learn`, `pytest`.
- **Limitation:** 29% of repos have no dependency file at the root. They're often research code with dependencies only in the README, or in subfolders. This biases the study toward "packaged" projects. Mention it in the report.

---

## Step 3: Exploratory data analysis (`notebooks/03_eda.ipynb`)

**Goal:** understand the data before mining it. The notebook is already executed, so open it in Anaconda Jupyter with the kernel "Python (datamining-github)". The figures are in `reports/figures/03_*.png`. (`src/build_eda_notebook.py` regenerates the notebook.)

### 3.1 What we computed, and why
| Analysis | Method | Why |
|---|---|---|
| Popularity | histogram of stars, **log scale** | stars are a long tail (median 314, max 168k) |
| Age | projects per creation year | to see the time coverage and the bias of the threshold |
| Basket size | histogram + 99th percentile | to find abnormal baskets |
| Frozen environments | `requirements.txt` with 30+ lines and 90%+ pinned with `==` | `pip freeze` dumps aren't real choices |
| Most common technologies | % of projects, per kind | to know what dominates |
| Co-occurrence | **Jaccard** = both / either, top 35, rows ordered by hierarchical clustering | raw counts are dominated by numpy; Jaccard corrects for popularity |
| Frameworks over time | % of projects per creation year using torch/tensorflow/keras/jax | change in the ecosystem |
| Popularity vs basket size | **Spearman** correlation (on ranks) | robust to the long tail |

### 3.2 Findings
- **Baskets:** median 13 technologies, 99th percentile about 112, max 317. **152 projects (4.1%) are frozen** (median basket 40 vs 12).
  → **Decision for Step 4:** exclude frozen projects and baskets above the 99th percentile from rule mining.
- **numpy is in 70% of projects**, so rules with numpy will have high confidence but a lift near 1 → **rank rules by lift**.
- **Three clear blocks** in the heatmap:
  1. Scientific stack: numpy, scipy, matplotlib, pandas, scikit-learn, tqdm
  2. Software-engineering stack: pytest, pytest-cov, github-actions, pre-commit, ruff, black, sphinx, readthedocs
  3. DL / vision stack: torch, torchvision, pillow, opencv, transformers, einops
- **Strongest pairs:** numpy-scipy (J=0.51), github-actions-pytest (0.49), torch-torchvision (0.47).
- **PyTorch overtook TensorFlow in 2018:** torch went from 9% (2016) to about 60% (2022+), and TensorFlow from 32% (2017) to about 5%. They're substitutes: only 150 projects use both.
- **Stars vs basket size:** Spearman rho = 0.13, a weak link.
- **Biases to state:** the 100-star threshold under-represents recent projects (2025-26), and 29% of projects have no dependency file at their root.

### 2.9 Second cleaning pass (found during Step 4)
The list of items with support ≥ 1% still contained **conda system libraries** (`libpng`, `jpeg`, `icu`, `libgomp`, `mkl-service`, `numpy-base`, `_libgcc_mutex`...), from `conda env export` files, plus **Jupyter internals** (`nbformat`, `pickleshare`, `backcall`, `terminado`...) and **stdlib backports** (`argparse`, `dataclasses`).
- We added three lists to `clean.py`: `CONDA_SYSTEM`, more `TRANSITIVE`, and `STDLIB_BACKPORTS`.
- The name normalization now also strips leading `-`, so `_libgcc_mutex` becomes `libgcc-mutex`.
- Steps 2, 3 and 4 were rerun, which explains the small changes: 3,713 projects kept, 7,722 distinct technologies.

---

## Step 4: Association rules (`notebooks/04_association_rules.ipynb`)

**Goal:** answer question 1, "which technologies are used together?". (`src/build_rules_notebook.py` regenerates the notebook.)

### 4.1 Method
- **Transactions:** 3,535 projects. We excluded the 152 frozen projects and the 26 baskets above the 99th percentile (112 technologies). Items are the 208 technologies with support ≥ 1%, as a one-hot matrix of 3,535 × 208.
- **Algorithm: FP-Growth** (`mlxtend`). Checked against Apriori (notebook 04, section 2.1): exactly the same itemsets. FP-Growth has no clear speed advantage on our data (small table, `max_len = 4`). `max_len = 4`.
- **Choosing min_support** by testing values:

| min_support | min #projects | itemsets | rules (conf ≥ 0.5) |
|---|---|---|---|
| 5% | 177 | 918 | 2,123 |
| 3% | 107 | 2,693 | 6,579 |
| **2%** | **71** | **6,437** | **16,077** |
| 1.5% | 54 | 11,263 | 28,623 |
| 1% | 36 | 25,596 | 65,498 |

→ **2%**: frequent enough to be reliable (71 or more projects), and low enough to see specialised stacks.
- **Rule filters:** confidence ≥ 0.5, **lift ≥ 1.5**, one consequent → 8,550 rules.
- **Redundancy pruning:** a longer rule is kept only if its confidence beats every shorter version (same consequent, antecedent a subset) by at least 5%. 5,125 rules removed → **3,425 rules**.
- **"Same family" flag:** obvious rules like `pytest-cov ⇒ pytest` or `torchvision ⇒ torch` (180 rules) are flagged and set aside in the rankings.
- **Substitutes:** lift of chosen pairs of competing tools (lift < 1 = they avoid each other).
- **Rule network → stacks:** nodes are technologies, edges are rules with lift ≥ 2, and **Louvain** finds communities. `numpy` (> 50% support) is excluded as "universal". Sorted inputs and a fixed seed make it **reproducible** (checked by running it twice).

### 4.2 Results
**6 stacks (modularity 0.347):**
1. **Software engineering:** github-actions, pytest, pre-commit, ruff, black, mypy, uv, docker, sphinx, readthedocs
2. **Computer vision / DL research:** scipy, matplotlib, tqdm, pillow, torchvision, opencv, einops, tensorboard
3. **Classic ML / data science:** pandas, scikit-learn, tensorflow, keras, seaborn, jupyter, xgboost, statsmodels
4. **Modern NLP / LLM:** torch, transformers, accelerate, datasets, peft, lightning
5. **Web API:** fastapi, uvicorn, pydantic
6. **Legacy packaging:** setuptools, travis-ci

**Top rules:**
- `uvicorn ⇒ fastapi` (lift 22.9, conf 0.90)
- `{black, flake8} ⇒ isort` (lift 13.2)
- `{torch, torchmetrics} ⇒ lightning` (11.8)
- `{accelerate, transformers} ⇒ datasets` (10.3)
- `peft ⇒ transformers` (conf 0.96)
- `xgboost ⇒ scikit-learn` (conf 0.93)
- Backbone: `pytest ⇒ github-actions` (support 25%, conf 0.79)

**Substitutes:**
- setuptools / uv (lift 0.22), poetry / uv (0.35)
- torch / keras (0.38), torch / tensorflow (0.57)
- flake8 / ruff (0.61)
- black / ruff are *complements* (2.4)

**Outputs:** `data/processed/association_rules.csv`, `data/processed/tech_communities.csv`, and figures `reports/figures/04_rules_scatter.png` and `04_rules_network.png`.

**Limits:** co-occurrence is not causality; only popular projects; the stacks depend on the lift threshold and Louvain's resolution.

### 4.3 Robustness check: author bias (added after Step 5)
We redid the mining with at most 5 projects per owner (3,317 projects). The support of einops fell from 11.8% to 7.7%, since `lucidrains` uses it everywhere. **49 of the 50 strongest rules still pass the thresholds**, and the 6 stacks are unchanged. The rules are robust to author bias.

---

## Step 5: Clustering (`notebooks/05_clustering.ipynb`)

**Goal:** answer question 2, "can we distinguish families of projects?". (`src/build_clustering_notebook.py` regenerates the notebook; the family names are in `src/cluster_names.json` and the conclusion in `src/clustering_conclusion.md`.)

### 5.1 Method
1. **Projects:** the same 3,535 as Step 4, **capped at 5 per owner** (their most-starred), giving 3,317, then 3,312 with at least one item. **Why:** a first test produced a cluster of 175 projects where 144 belonged to `lucidrains` (one developer, one template).
2. **Features:** binary projects × 208 technologies → **TF-IDF** (rare technologies weigh more; numpy has the lowest IDF) → **SVD, 50 dimensions** (58% of the variance; removes noise) → **L2 normalisation** (Euclidean distance behaves like cosine).
3. **Choosing k** (k = 2 to 12): elbow (inertia), silhouette (cosine), and **stability** (mean ARI between 8 runs with different random seeds).

| k | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| silhouette | 0.118 | 0.125 | **0.125** | 0.133 | 0.133 | 0.129 | 0.125 |
| stability (ARI) | 0.991 | 0.985 | **0.987** | 0.748 | 0.833 | 0.710 | 0.849 |

   **Rule:** the largest k with stability ≥ 0.95 → **k = 6**. The silhouette is nearly flat, so stability decides.
4. **K-Means** with k = 6, `n_init = 20`. Stability against 10 other seeds: **ARI = 0.984**.
5. **Check with Ward hierarchical clustering:** ARI = 0.27. Ward finds the same cores but different borders. Average linkage was rejected because of chaining (one giant cluster).
6. **Interpretation:** characteristic technologies (share ≥ 25%, ranked by over-representation), median stars and year, % pytest, % CI; t-SNE map; heatmap of families × Step 4 stacks; Kruskal-Wallis test on stars.

### 5.2 Results: 6 families
| family | n | characteristic technologies | tests / CI | year | stars (median) |
|---|---|---|---|---|---|
| DL research (vision) | 891 | torch, torchvision, opencv, pillow | 8% / 12% | 2021 | 263 |
| Scientific / classic ML packages | 797 | setuptools, scikit-learn, pandas, scipy | 18% / 48% | 2019 | 344 |
| Engineered libraries | 629 | pytest, ruff, mypy, pre-commit, sphinx | 93% / 93% | 2020 | 354 |
| TensorFlow / Keras era | 406 | tensorflow, keras, h5py | 8% / 10% | 2018 | 278 |
| LLM / HuggingFace | 307 | transformers, accelerate, datasets | 30% / 42% | 2023 | 392 |
| AI apps & web services | 282 | fastapi, uvicorn, pydantic, docker | 50% / 65% | 2023 | 346 |

- **Two axes:** the domain (vision / NLP / tabular / web) and the engineering level (research code vs tested libraries).
- **Generations:** TF/Keras (2018) → PyTorch research (2021) → LLM and AI apps (2023).
- **Consistent with the Step 4 stacks:** LLM ↔ NLP stack (39%), AI apps ↔ web API stack (39%), engineered ↔ software-engineering stack (25%), DL research ↔ computer-vision stack (26%).
- **Popularity differs between families:** Kruskal-Wallis p = 7.8e-11.
- **Limits:** silhouette ≈ 0.13 (families overlap; they're tendencies, not boxes), and Ward agrees only partly (ARI 0.27).

**Outputs:** `data/processed/project_families.csv`, `data/processed/family_profiles.csv`, and figures `reports/figures/05_*.png`.

---

## After the analysis: improvements taken from Ziyad's version (2026-11-16)
Ziyad built a separate "language-only" pipeline (`github-ecosystem-miner`). We compared the two and brought three of its strengths into this project:
1. **403 handling:** GitHub returns 403 both for rate limits and for permission errors. `retry_decision()` in `src/github_client.py` now separates them: rate limits wait and retry, while a permission error stops immediately with a clear message (before, it was retried up to 8 times).
2. **Unit tests** (`tests/`, 23 tests, all passing): the quota decision for every error type, and the cleaning parsers, including a test for each bug found during the project.
3. **README.md:** setup, run order, tests, analysis choices, troubleshooting, team.

No data or results changed: the quota logic only matters when collecting, and `clean.py` was not modified.
