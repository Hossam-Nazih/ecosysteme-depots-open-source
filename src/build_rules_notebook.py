"""Builds notebooks/04_association_rules.ipynb.   Usage: python src/build_rules_notebook.py"""
from pathlib import Path
import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "04_association_rules.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 4: Association rules, "which technologies are used together?"
**Projet Data Mining: Écosystème de dépôts open source** (Équipe 10: NAZIH Hossam & SABBAR Ziyad)

This step answers the **first question** of the problématique.

### The idea (market basket analysis)
Each project is a **basket**, and its technologies are the **items**. We look for rules of the form

$$\{A, B\} \Rightarrow \{C\}$$

meaning *"projects that use A and B also tend to use C"*.

### The 3 measures of a rule
| measure | formula | meaning | example |
|---|---|---|---|
| **support** | P(A and C) | how frequent the combination is | 5% of projects use torch **and** torchvision |
| **confidence** | P(C given A) = support(A,C) / support(A) | when A is there, how often C is too | 50% of torch projects also use torchvision |
| **lift** | confidence / P(C) | how many **times more** likely C is when A is there, compared to chance | lift 3 = three times more likely than for a random project |

- **lift = 1** means independent, no link.
- **lift > 1** means used together (complements).
- **lift < 1** means they avoid each other (substitutes).

**Why lift matters here:** numpy is in 70% of projects, so "X ⇒ numpy" always has high confidence, even when X has nothing to do with numpy. Lift removes that effect.

### The algorithm: FP-Growth
1. Find every **frequent itemset**, i.e. every combination of technologies whose support is at least `min_support`.
2. From each itemset, build the rules and compute confidence and lift.

**Apriori** is the other classic algorithm. It tests candidate combinations level by level (pairs, then triples...), while FP-Growth compresses the baskets into a tree (the FP-tree). Both must find exactly the same itemsets: we check this on our data in section 2.1.
""")

code(r"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx
from mlxtend.frequent_patterns import fpgrowth, association_rules

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC, FIG = ROOT / "data" / "processed", ROOT / "reports" / "figures"
pd.set_option("display.max_colwidth", 80, "display.width", 200)

SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#b5b4ad"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10, "figure.dpi": 110,
})
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight"); plt.show()
fmt = lambda s: ", ".join(sorted(s))
""")

md(r"""
## 1. Build the transactions
We apply the decision made in Step 3 (EDA):
- **Exclude frozen environments** (`pip freeze` dumps): they list everything installed on the developer's PC, not real choices.
- **Exclude the 1% biggest baskets** (more than the 99th percentile): same problem, mostly exported conda environments.

Then we keep only technologies used by **at least 1% of the projects**. A technology used by 3 projects can't produce a reliable rule anyway, and it would only slow the algorithm down.
""")
code(r"""
repos = pd.read_csv(PROC / "repos_eda.csv")
tech = pd.read_csv(PROC / "repo_tech.csv")

p99 = repos.n_techs.quantile(0.99)
mask = ~repos.frozen & (repos.n_techs <= p99)
print(f"projects kept after Step 2      : {len(repos):,}")
print(f"  - frozen environments         : {repos.frozen.sum():,}")
print(f"  - baskets > p99 ({p99:.0f} techs)    : {(~repos.frozen & (repos.n_techs > p99)).sum():,}")
txn_repos = repos.loc[mask, "full_name"]
print(f"transactions for mining         : {len(txn_repos):,}")

t = tech[tech.full_name.isin(txn_repos)]
item_share = t.groupby("tech").full_name.nunique() / len(txn_repos)
items = item_share[item_share >= 0.01].index
print(f"items (technologies) with support >= 1%: {len(items)} (out of {t.tech.nunique():,})")

# one-hot matrix: rows = projects, columns = technologies, True if used
basket = (t[t.tech.isin(items)].assign(v=True)
            .pivot_table(index="full_name", columns="tech", values="v", fill_value=False, aggfunc="any")
            .reindex(txn_repos, fill_value=False).astype(bool))
print("basket matrix:", basket.shape)
basket.iloc[:5, :8]
""")

md(r"""
## 2. Choose `min_support`
Too high a threshold finds only the obvious rules (numpy, scipy...). Too low a threshold gives an explosion of itemsets that nobody can read. We **test several values** and look at how many itemsets and rules we get. `max_len = 4` limits the rules to at most 4 technologies, since longer rules are unreadable.
""")
code(r"""
import time
rows = []
for ms in [0.05, 0.03, 0.02, 0.015, 0.01]:
    t0 = time.time()
    fi = fpgrowth(basket, min_support=ms, use_colnames=True, max_len=4)
    r = association_rules(fi, num_itemsets=len(basket), metric="confidence", min_threshold=0.5)
    rows.append({"min_support": ms, "min #projects": int(np.ceil(ms * len(basket))),
                 "frequent itemsets": len(fi), "rules (conf>=0.5)": len(r),
                 "rules with lift>=2": int((r.lift >= 2).sum()), "seconds": round(time.time() - t0, 1)})
grid = pd.DataFrame(rows); grid
""")

md(r"""
**Choice: `min_support = 0.02`.**
- A combination must appear in at least about 70 projects, which is enough to trust it.
- It's low enough to see specialised stacks (NLP, vision, web...), not only the scientific core.
- The number of rules stays manageable, especially after removing redundant rules (section 4).
""")
code(r"""
MIN_SUPPORT, MIN_CONF, MIN_LIFT = 0.02, 0.5, 1.5
fi = fpgrowth(basket, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
fi["size"] = fi.itemsets.apply(len)
print(f"{len(fi):,} frequent itemsets")
print(fi["size"].value_counts().sort_index().rename("itemsets by size").to_string())
""")

md(r"""
### 2.1 Second algorithm: Apriori
We run **Apriori** on the same baskets with the same `min_support`, and compare it with FP-Growth:
- **Same result?** Both are exact algorithms, so they must find the same itemsets with the same support.
- **Same speed?** FP-Growth is usually faster on very large data. We measure it on ours instead of assuming it (median of 5 runs).
""")
code(r"""
from mlxtend.frequent_patterns import apriori

def run(algo, ms, n=5):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        res = algo(basket, min_support=ms, use_colnames=True, max_len=4)
        times.append(time.perf_counter() - t0)
    return dict(zip(res.itemsets, res.support.round(9))), np.median(times)

rows = []
for ms in [0.05, 0.03, 0.02, 0.01]:
    fp, t_fp = run(fpgrowth, ms)
    ap, t_ap = run(apriori, ms)
    rows.append({"min_support": ms, "itemsets FP-Growth": len(fp), "itemsets Apriori": len(ap),
                 "identical": fp == ap, "FP-Growth (s)": round(t_fp, 3), "Apriori (s)": round(t_ap, 3)})
pd.DataFrame(rows)
""")
md(r"""
**Result:** the two algorithms find **exactly the same itemsets with the same support**, so the rules do not depend on the algorithm. Both are fast on our data. FP-Growth has no clear speed advantage here: the table is small (3,535 × 208) and itemsets are limited to 4 technologies. We keep the FP-Growth result for the next sections.
""")

md(r"""
## 3. Generate the rules
Thresholds:
- **confidence ≥ 0.5**: the rule is true at least half the time.
- **lift ≥ 1.5**: the link is at least 50% stronger than chance.
- **one consequent** (one technology on the right side): easier to read and to act on ("if you use A and B, you probably need C").
""")
code(r"""
rules = association_rules(fi, num_itemsets=len(basket), metric="confidence", min_threshold=MIN_CONF)
rules = rules[(rules.lift >= MIN_LIFT) & (rules.consequents.apply(len) == 1)].copy()
rules["antecedent"] = rules.antecedents.apply(fmt)
rules["consequent"] = rules.consequents.apply(lambda s: next(iter(s)))
rules["n_antecedent"] = rules.antecedents.apply(len)
print(f"{len(rules):,} rules with confidence >= {MIN_CONF}, lift >= {MIN_LIFT}, one consequent")
""")

md(r"""
## 4. Clean the rules: redundancy and "obvious" rules
### 4.1 Redundant rules
If `{torch} ⇒ torchvision` has confidence 0.50 and `{torch, numpy} ⇒ torchvision` has confidence 0.51, the second rule **adds nothing**: numpy is just noise. **Rule:** we keep a longer rule only if its confidence beats **every** shorter version of it (same consequent, antecedent a subset) by at least **5%**.

### 4.2 "Same family" rules
`pytest-cov ⇒ pytest` and `torchvision ⇒ torch` are true but obvious: `pytest-cov` is a pytest plugin, and torchvision is part of the PyTorch project. We **flag** them (`same_family = True`) instead of deleting them, so the interesting rules are the ones that link **different** projects.
""")
code(r"""
def is_redundant(row, by_cons):
    best_sub = 0.0
    for sub in by_cons.get(row.consequent, []):
        if sub[0] < row.antecedents:                   # proper subset
            best_sub = max(best_sub, sub[1])
    return row.confidence <= best_sub * 1.05

by_cons = {}
for r in rules.itertuples():
    by_cons.setdefault(r.consequent, []).append((r.antecedents, r.confidence))
rules["redundant"] = [is_redundant(r, by_cons) for r in rules.itertuples()]

FAMILIES = ["torch", "pytest", "sphinx", "tensorflow", "jupyter", "flake8", "mkdocs", "docker",
            "google", "azure", "aws", "opentelemetry", "langchain", "llama", "types-", "nvidia", "jax", "flax"]
def family(name):
    n = name.replace("lang:", "")
    for f in FAMILIES:
        if n.startswith(f) or n.endswith("-" + f) or n == f:
            return f
    return n.split("-")[0]
rules["same_family"] = rules.apply(
    lambda r: family(r.consequent) in {family(a) for a in r.antecedents}, axis=1)

clean = rules[~rules.redundant].sort_values("lift", ascending=False)
print(f"rules before cleaning : {len(rules):,}")
print(f"redundant removed     : {rules.redundant.sum():,}")
print(f"rules kept            : {len(clean):,}  (of which same-family: {clean.same_family.sum()})")
clean.to_csv(PROC / "association_rules.csv", index=False,
             columns=["antecedent", "consequent", "support", "confidence", "lift", "leverage",
                      "conviction", "n_antecedent", "same_family"])
""")

md(r"""
## 5. Overview of all the rules
Each dot is one rule. **x** = support (how frequent), **y** = confidence (how reliable), **color** = lift (how strong compared to chance). The interesting rules are **dark** (high lift), even when their support is small: they're specialised stacks.
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 4.6))
sc = ax.scatter(clean.support, clean.confidence, c=clean.lift, cmap=BLUES, s=14,
                vmin=MIN_LIFT, vmax=clean.lift.quantile(0.98), linewidths=0, alpha=0.85)
ax.set_xscale("log")
ax.set_xlabel("support (log): share of projects containing the rule")
ax.set_ylabel("confidence")
cb = fig.colorbar(sc, ax=ax); cb.set_label("lift", color=INK2); cb.outline.set_visible(False)
ax.set_title(f"{len(clean):,} non-redundant rules")
save(fig, "04_rules_scatter")
""")

md(r"""
## 6. The rules to read
### 6.1 Strongest rules overall (by lift), excluding same-family rules
""")
code(r"""
show = ["antecedent", "consequent", "support", "confidence", "lift"]
interesting = clean[~clean.same_family]
interesting[show].head(25).round(3).reset_index(drop=True)
""")

md(r"""
### 6.2 One rule per consequent
The top list is often dominated by a single stack (many rules ending in the same technology). To see the **diversity**, we keep the **best rule for each consequent**.
""")
code(r"""
best_per_cons = interesting.sort_values("lift", ascending=False).drop_duplicates("consequent")
best_per_cons[show].head(30).round(3).reset_index(drop=True)
""")

md(r"""
### 6.3 Frequent and reliable rules (high support, high confidence)
These are the "backbone" of the ecosystem: less surprising, but they concern many projects.
""")
code(r"""
clean[(clean.support >= 0.08) & (clean.confidence >= 0.7)].sort_values("support", ascending=False)[show] \
    .head(15).round(3).reset_index(drop=True)
""")

md(r"""
### 6.4 Rules between tooling and code
Do some **libraries** predict **engineering practices** (CI, Docker, linters)? For example, do web projects (FastAPI) ship a Dockerfile?
""")
code(r"""
kind = tech.drop_duplicates("tech").set_index("tech").kind
cross = interesting[interesting.apply(
    lambda r: kind.get(r.consequent) == "tooling" and all(kind.get(a) == "package" for a in r.antecedents), axis=1)]
cross[show].head(15).round(3).reset_index(drop=True)
""")

md(r"""
## 7. Substitutes: technologies that avoid each other (lift < 1)
Association rules only show what goes **together**. Lift below 1 shows the opposite: two technologies that are rarely used in the same project, typically **competing** tools (same job, different choice).
""")
code(r"""
pairs = [("torch", "tensorflow"), ("torch", "keras"), ("torch", "jax"), ("tensorflow", "jax"),
         ("pytest", "nose"), ("black", "ruff"), ("flake8", "ruff"), ("isort", "ruff"),
         ("flask", "fastapi"), ("matplotlib", "plotly"), ("poetry", "uv"), ("setuptools", "uv"),
         ("wandb", "tensorboard"), ("lightning", "accelerate"), ("opencv", "pillow")]
B = basket
def pair_stats(a, b):
    if a not in B or b not in B:
        return None
    pa, pb, pab = B[a].mean(), B[b].mean(), (B[a] & B[b]).mean()
    return {"A": a, "B": b, "P(A)": pa, "P(B)": pb, "P(A and B)": pab,
            "expected if independent": pa * pb, "lift": pab / (pa * pb), "projects with both": int((B[a] & B[b]).sum())}
subst = pd.DataFrame([s for s in (pair_stats(a, b) for a, b in pairs) if s]).sort_values("lift")
subst.round(4).reset_index(drop=True)
""")

md(r"""
## 8. The technology network: from rules to "stacks"
We turn the rules into a **graph**:
- each **node** is a technology
- an **edge** joins two technologies when a strong rule (lift ≥ 2) links them
- the edge weight is the best lift between them

Then the **Louvain** algorithm finds **communities**: groups of nodes much more connected to each other than to the rest. Each community is a **technology stack**.

**Universal technologies** (used by more than 50% of projects, i.e. `numpy`) are left out of the graph. They're linked to every stack, so Louvain would put them in one stack at random. We report them separately as the shared base of the ecosystem.
""")
code(r"""
share_all = basket.mean()
UNIVERSAL = set(share_all[share_all > 0.5].index)
print("universal technologies (excluded from the graph):", UNIVERSAL)
G = nx.Graph()
strong = interesting[interesting.lift >= 2].sort_values(["lift", "antecedent", "consequent"], ascending=[False, True, True])
for r in strong.itertuples():          # sorted => same graph, same communities at every run
    if r.consequent in UNIVERSAL:
        continue
    for a in sorted(r.antecedents):
        if a in UNIVERSAL:
            continue
        w = G.get_edge_data(a, r.consequent, {}).get("weight", 0)
        G.add_edge(a, r.consequent, weight=max(w, r.lift))
print(f"graph: {G.number_of_nodes()} technologies, {G.number_of_edges()} links")

G = nx.Graph(sorted(G.edges(data=True)))               # canonical node/edge order
comms = nx.community.louvain_communities(G, weight="weight", seed=42, resolution=1.0)
comms = sorted(comms, key=lambda c: (-len(c), sorted(c)))
print(f"modularity = {nx.community.modularity(G, comms, weight='weight'):.3f}  "
      "(> 0.3 means a clear community structure)\n")
share_all = basket.mean()
for i, c in enumerate(comms):
    top = sorted(c, key=lambda x: -share_all.get(x, 0))
    print(f"stack {i+1} ({len(c)} techs): {', '.join(top[:14])}{' ...' if len(top) > 14 else ''}")
""")

md(r"""
### 8.1 Drawing the network
We show the 45 most frequent technologies (to stay readable). Node size = popularity; color = community (stack). Stacks beyond the 8th are drawn in gray ("other").
""")
code(r"""
N_SHOW = 45
keep = sorted(G.nodes, key=lambda x: -share_all.get(x, 0))[:N_SHOW]
H = G.subgraph(keep).copy()
H.remove_nodes_from([n for n in list(H.nodes) if H.degree(n) == 0])
comm_of = {n: i for i, c in enumerate(comms) for n in c}
pos = nx.kamada_kawai_layout(H, weight=None)          # distances follow the graph structure, spreads nodes evenly

fig, ax = plt.subplots(figsize=(14, 11))
ax.grid(False); ax.axis("off")
nx.draw_networkx_edges(H, pos, ax=ax, edge_color=GRID, width=[0.4 + 0.25 * H[u][v]["weight"] ** 0.5 for u, v in H.edges])
colors = [CAT[comm_of[n]] if comm_of[n] < len(CAT) else MUTED for n in H.nodes]
sizes = [80 + 1100 * share_all.get(n, 0) for n in H.nodes]
nx.draw_networkx_nodes(H, pos, ax=ax, node_color=colors, node_size=sizes, edgecolors=SURFACE, linewidths=2)
for n, (x, y) in pos.items():
    r = (80 + 1100 * share_all.get(n, 0)) ** 0.5 / 900     # radius of the node, in axis units (approx.)
    ax.text(x, y + r + 0.012, n, ha="center", va="bottom", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.8))
used = sorted({comm_of[n] for n in H.nodes})
for i in used:
    label = ", ".join(sorted(comms[i], key=lambda x: -share_all.get(x, 0))[:3])
    ax.scatter([], [], color=CAT[i] if i < len(CAT) else MUTED, s=80, label=f"stack {i+1}: {label}...")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), frameon=False, fontsize=9, ncols=2)
ax.set_title("Technology network: links = association rules with lift >= 2, colors = Louvain communities")
save(fig, "04_rules_network")
""")

md(r"""
## 9. Robustness check: author bias
In Step 5 we found that one developer (`lucidrains`) owns 158 projects built from the same template (torch + einops + GitHub Actions). Could this bias the rules? We **redo the mining with at most 5 projects per owner** (their most starred) and compare.
""")
code(r"""
cap_repos = repos.loc[mask].sort_values("stars", ascending=False).groupby("owner").head(5).full_name
b2 = basket.loc[basket.index.isin(cap_repos)]
fi2 = fpgrowth(b2, min_support=MIN_SUPPORT, use_colnames=True, max_len=4)
r2 = association_rules(fi2, num_itemsets=len(b2), metric="confidence", min_threshold=MIN_CONF)
r2 = r2[(r2.lift >= MIN_LIFT) & (r2.consequents.apply(len) == 1)]
key = lambda df: set(zip(df.antecedents.apply(frozenset), df.consequents.apply(frozenset)))
top_full = interesting.head(50)
kept_top = len(key(top_full) & key(r2))
print(f"projects: {len(basket):,} -> {len(b2):,}")
print(f"einops support: {basket['einops'].mean():.1%} -> {b2['einops'].mean():.1%}")
print(f"rules (before redundancy pruning): {len(rules):,} -> {len(r2):,}")
print(f"of the 50 strongest rules, {kept_top} still pass the thresholds with the cap")
lost = top_full[~top_full.apply(lambda r: (frozenset(r.antecedents), frozenset(r.consequents)) in key(r2), axis=1)]
print("\nrules that disappear with the cap:")
print(lost[show].round(3).to_string(index=False) if len(lost) else "  none")
""")

md(r"""
## 10. Save
- `data/processed/association_rules.csv`: all non-redundant rules
- `data/processed/tech_communities.csv`: technology → stack (reused in Step 5 to interpret the project families)
""")
code(r"""
pd.DataFrame([(n, i + 1) for i, c in enumerate(comms) for n in c], columns=["tech", "stack"]) \
  .to_csv(PROC / "tech_communities.csv", index=False)
print("saved association_rules.csv and tech_communities.csv")
""")

md(r"""
## 11. What we learned: answer to question 1, "which technologies are used together?"

**Setup:** 3,535 projects (frozen environments and the 1% biggest baskets excluded), 208 technologies with support ≥ 1%. FP-Growth with min_support = 2% (at least 71 projects), confidence ≥ 0.5, lift ≥ 1.5 gives **8,550 rules → 3,425 after removing redundant ones**.

**1. The ecosystem is organised in 6 technology stacks** (Louvain on the rule network, modularity = 0.35):

| # | stack | core technologies | interpretation |
|---|---|---|---|
| 1 | **Software engineering** | github-actions, pytest, pre-commit, ruff, black, mypy, uv, docker, sphinx, readthedocs | well-maintained libraries: tests, CI, linting, docs |
| 2 | **Computer vision / DL research** | scipy, matplotlib, tqdm, pillow, torchvision, opencv, einops, tensorboard | research code for images |
| 3 | **Classic ML / data science** | pandas, scikit-learn, tensorflow, keras, seaborn, jupyter, xgboost, statsmodels | tabular data, notebooks, classic ML |
| 4 | **Modern NLP / LLM (HuggingFace)** | torch, transformers, accelerate, datasets, peft, lightning | language models, fine-tuning |
| 5 | **Web API** | fastapi, uvicorn, pydantic | serving models as APIs |
| 6 | **Legacy packaging** | setuptools, travis-ci | older projects (Travis CI was the standard before GitHub Actions) |

`numpy` (in 70% of projects) is the **shared base** of all stacks.

**2. The strongest rules (highest lift)**
- `uvicorn ⇒ fastapi` (confidence 0.90, **lift 22.9**): the strongest link in the ecosystem. FastAPI needs an ASGI server, and uvicorn is the standard one.
- `{black, flake8} ⇒ isort` (lift 13.2) and `isort ⇒ black` (conf 0.88): the "classic" linting trio.
- `{torch, torchmetrics} ⇒ lightning` (lift 11.8): the PyTorch Lightning ecosystem.
- `{accelerate, transformers} ⇒ datasets` (lift 10.3), `peft ⇒ transformers` (conf 0.96): the HuggingFace stack for fine-tuning LLMs.
- `nbsphinx ⇒ sphinx`, `myst-parser ⇒ sphinx` (conf ≈ 0.97): the documentation toolchain.
- `xgboost ⇒ scikit-learn` (conf 0.93), `{keras, scikit-learn} ⇒ tensorflow` (lift 5.0).

**3. The backbone (high support):** `pytest ⇒ github-actions` (25% of projects, conf 0.79). Projects that write tests also automate them in CI.

**4. Substitutes (lift < 1), the technologies developers choose *between*:**
- **setuptools vs uv** (lift 0.22) and **poetry vs uv** (0.35): competing packaging tools, with uv the newest.
- **torch vs keras** (0.38) and **torch vs tensorflow** (0.57): competing DL frameworks.
- **flake8 vs ruff** (0.61): ruff replaces flake8.
- Surprise: **black and ruff** have lift 2.4 (complements, not substitutes). Many projects use ruff for linting and black for formatting, or are migrating from one to the other.

**Limits:** rules show **co-occurrence, not causality**; support is measured on popular projects (≥ 100 stars) only; the stacks depend on the lift ≥ 2 threshold and Louvain's resolution.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "datamining-github", "display_name": "Python (datamining-github)", "language": "python"}
nbf.write(nb, OUT)
print("written", OUT)
