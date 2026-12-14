"""Builds notebooks/03_eda.ipynb (cells = markdown explanation + code)."""
import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 3: Exploratory data analysis (EDA)
**Projet Data Mining: Écosystème de dépôts open source** (Équipe 10: NAZIH Hossam & SABBAR Ziyad)

**Goal of this step:** get to know the data *before* mining it. We want to answer:
1. What do the collected projects look like (popularity, age, topics)?
2. How many technologies does a project use, and are there abnormal "baskets"?
3. Which technologies are the most common?
4. Which technologies **seem** to appear together? This is a first look before the association rules of Step 4.
5. How did the ecosystem change over time (PyTorch vs TensorFlow)?

Inputs: the files produced by Step 2 in `data/processed/`. Figures are saved to `reports/figures/` for the report.
""")

code(r"""
import json, sqlite3, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC, FIG = ROOT / "data" / "processed", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- one consistent chart style for the whole report
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical order, never cycled
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10, "figure.dpi": 110,
})
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()
""")

md(r"""
## 1. Load the data
- `repos.csv`: one row per collected project. We keep the rows with `kept == True`, i.e. the ones that passed the Step 2 filters.
- `repo_tech.csv`: the **baskets**, one row per (project, technology).
- `tech_counts.csv`: how many projects use each technology.
""")
code(r"""
repos_all = pd.read_csv(PROC / "repos.csv", parse_dates=["created_at", "pushed_at"])
repos = repos_all[repos_all.kept].copy()
tech = pd.read_csv(PROC / "repo_tech.csv")
counts = pd.read_csv(PROC / "tech_counts.csv")
report = json.loads((PROC / "cleaning_report.json").read_text())

print(f"projects collected : {len(repos_all):,}")
print(f"projects kept      : {len(repos):,}")
print(f"(project, tech) rows: {len(tech):,}")
print(f"distinct techs     : {tech.tech.nunique():,}")
tech.groupby("kind").agg(rows=("tech", "size"), distinct=("tech", "nunique"))
""")

md(r"""
## 2. What do the projects look like?
### 2.1 Popularity (stars)
Star counts are **very unequal**: a few huge projects and many small ones (a "long tail"). A normal axis would squash everything to the left, so we use a **logarithmic** x-axis, where each step is ×10.
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.logspace(np.log10(100), np.log10(repos.stars.max()), 40)
ax.hist(repos.stars, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1)
ax.set_xscale("log")
ax.set_xlabel("stars (log scale)"); ax.set_ylabel("number of projects")
ax.set_title("Most projects have 100-1,000 stars; a few have tens of thousands")
save(fig, "03_stars_distribution")
repos.stars.describe(percentiles=[.25, .5, .75, .9, .99]).round(0)
""")

md(r"""
### 2.2 Age: when were the projects created?
""")
code(r"""
year = repos.created_at.dt.year.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(year.index, year.values, color=BLUE, width=0.8)
ax.set_xlabel("creation year"); ax.set_ylabel("number of projects")
ax.set_title("Creation year of the projects")
save(fig, "03_creation_year")
year.to_frame("projects").T
""")

md(r"""
### 2.3 Topic overlap
A project can carry several of our 3 topics, so it was found by several searches (and deduplicated in Step 1).
""")
code(r"""
combo = repos.found_by_topic.apply(lambda s: " + ".join(json.loads(s))).value_counts()
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(combo.index[::-1], combo.values[::-1], color=BLUE, height=0.65)
for y, v in enumerate(combo.values[::-1]):
    ax.text(v + 15, y, f"{v:,}", va="center", color=INK2, fontsize=9)
ax.set_xlabel("number of projects"); ax.grid(axis="y", visible=False)
ax.set_title("Which search topic(s) found each project")
save(fig, "03_topic_overlap")
""")

md(r"""
## 3. Basket size: how many technologies per project?
""")
code(r"""
size = repos.n_techs
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(size.clip(upper=100), bins=50, color=BLUE, edgecolor=SURFACE, linewidth=1)
ax.axvline(size.median(), color=INK, linewidth=1.2, linestyle="--")
ax.text(size.median() + 1.5, ax.get_ylim()[1] * 0.9, f"median = {size.median():.0f}", color=INK)
ax.set_xlabel("technologies per project (values > 100 grouped at 100)"); ax.set_ylabel("number of projects")
ax.set_title("A typical project uses about a dozen technologies")
save(fig, "03_basket_size")
size.describe(percentiles=[.5, .9, .95, .99]).round(1)
""")

md(r"""
### 3.1 The abnormal baskets: "frozen" environments
Some projects list hundreds of packages. We suspect `requirements.txt` files produced with `pip freeze`, which dump the developer's **entire environment** (every package installed on their PC, with an exact version `==`), not the project's real choices.

**Test:** a `requirements.txt` is "frozen" if it has at least 30 entries **and** at least 90% of them are pinned with `==`.
""")
code(r"""
con = sqlite3.connect(ROOT / "data" / "raw" / "github.db")
req = pd.read_sql("SELECT full_name, requirements_txt FROM repo_details WHERE requirements_txt IS NOT NULL", con)
con.close()

def freeze_stats(text):
    lines = [l.split("#")[0].strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not l.startswith("-")]
    pinned = sum("==" in l for l in lines)
    return len(lines), (pinned / len(lines) if lines else 0)

req[["req_lines", "pinned_ratio"]] = req.requirements_txt.apply(lambda t: pd.Series(freeze_stats(t)))
req["frozen"] = (req.req_lines >= 30) & (req.pinned_ratio >= 0.9)
repos = repos.merge(req[["full_name", "req_lines", "pinned_ratio", "frozen"]], on="full_name", how="left")
repos["frozen"] = repos.frozen.fillna(False).astype(bool)

print(f"frozen requirements files among kept projects: {repos.frozen.sum()} ({repos.frozen.mean():.1%})")
print(f"median basket size  frozen: {repos[repos.frozen].n_techs.median():.0f}   "
      f"not frozen: {repos[~repos.frozen].n_techs.median():.0f}")
repos.nlargest(10, "n_techs")[["full_name", "stars", "n_techs", "req_lines", "pinned_ratio", "frozen"]]
""")

md(r"""
## 4. Which technologies are the most common?
"Share" means the percentage of projects using the technology. We show each kind separately (packages, tooling, languages) because they don't compete with each other.
""")
code(r"""
def top_bar(kind, n, title, name, color=BLUE):
    d = counts[counts.kind == kind].head(n)
    fig, ax = plt.subplots(figsize=(8, 0.26 * n + 0.9))
    ax.barh(d.tech[::-1], d.share[::-1] * 100, color=color, height=0.7)
    for y, v in enumerate(d.share[::-1] * 100):
        ax.text(v + 0.6, y, f"{v:.0f}%", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("% of projects"); ax.grid(axis="y", visible=False)
    ax.set_title(title)
    save(fig, name)

top_bar("package", 30, "Top 30 Python packages", "03_top_packages")
""")
code(r"""
top_bar("tooling", 15, "Top 15 tools (detected from root files)", "03_top_tooling")
top_bar("language", 10, "Top 10 secondary languages (>= 5% of the code)", "03_top_languages")
""")

md(r"""
### 4.1 Which file did the technologies come from?
""")
code(r"""
src = (tech[tech.kind == "package"].groupby("source").full_name.nunique()
          .sort_values(ascending=False) / len(repos) * 100).round(1)
src.rename("% of kept projects having this file").to_frame()
""")

md(r"""
## 5. First look at "used together": co-occurrence heatmap
For each pair of technologies A and B we compute the **Jaccard similarity**:

$$J(A,B) = \frac{\text{projects using A and B}}{\text{projects using A or B}}$$

- 0 means they are never used together; 1 means they are always used together.
- Why not raw counts? Raw counts are dominated by `numpy` (70% of projects), so numpy would look "associated" with everything. Jaccard corrects for popularity.
- The rows and columns are **reordered by hierarchical clustering**, so technologies that go together form visible **dark blocks**. These blocks are a preview of the "stacks" and families of Steps 4 and 5.
""")
code(r"""
TOP = 35
top_techs = counts.drop_duplicates("tech").head(TOP).tech.tolist()
basket = (tech[tech.tech.isin(top_techs)].assign(v=1)
              .pivot_table(index="full_name", columns="tech", values="v", fill_value=0)
              .reindex(index=repos.full_name, fill_value=0)[top_techs])
X = basket.values.astype(bool)
inter = X.T.astype(int) @ X.astype(int)
n = X.sum(0)
jacc = inter / (n[:, None] + n[None, :] - inter)
np.fill_diagonal(jacc, 0)

D = 1 - jacc                      # distance = 1 - similarity
np.fill_diagonal(D, 0)
order = leaves_list(linkage(squareform(D, checks=False), "average"))
J = pd.DataFrame(jacc, index=top_techs, columns=top_techs).iloc[order, order]

fig, ax = plt.subplots(figsize=(10, 8.6))
im = ax.imshow(J.values, cmap=BLUES, vmin=0, vmax=J.values.max())
ax.set_xticks(range(TOP), J.columns, rotation=90, fontsize=8)
ax.set_yticks(range(TOP), J.index, fontsize=8)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.set_label("Jaccard similarity", color=INK2); cb.outline.set_visible(False)
ax.set_title(f"Co-occurrence of the {TOP} most common technologies (Jaccard, clustered order)")
save(fig, "03_cooccurrence_heatmap")
""")
code(r"""
pairs = (J.where(np.triu(np.ones(J.shape, bool), 1)).stack()
           .rename("jaccard").sort_values(ascending=False).head(15).round(3))
pairs.to_frame()
""")

md(r"""
## 6. Change over time: the deep learning frameworks
For each creation year, what % of projects use each framework? Only years with at least 40 projects are shown, so the percentages are reliable.
""")
code(r"""
fw = {"torch": BLUE, "tensorflow": ORANGE, "keras": AQUA, "jax": YELLOW}
uses = tech[tech.tech.isin(fw)].assign(v=1).pivot_table(index="full_name", columns="tech", values="v", fill_value=0)
yr = repos.set_index("full_name").created_at.dt.year
share = uses.reindex(yr.index, fill_value=0).groupby(yr).mean() * 100
nyear = yr.value_counts()
share = share[share.index.isin(nyear[nyear >= 40].index)]

fig, ax = plt.subplots(figsize=(8, 4))
for f, c in fw.items():
    ax.plot(share.index, share[f], color=c, linewidth=2, marker="o", markersize=5, label=f)
ax.set_xlabel("creation year of the project"); ax.set_ylabel("% of projects using it")
ax.legend(frameon=False, loc="upper left", ncols=4)
ax.set_ylim(0, share.values.max() * 1.18)
ax.set_title("Deep learning frameworks by project creation year")
save(fig, "03_frameworks_over_time")
share.round(1)
""")

md(r"""
### 6.1 Are the frameworks used together or instead of each other?
""")
code(r"""
u = uses.reindex(repos.full_name, fill_value=0)
both = lambda a, b: int(((u[a] == 1) & (u[b] == 1)).sum())
pd.DataFrame({
    "pair": ["torch & tensorflow", "tensorflow & keras", "torch & jax", "torch & keras"],
    "projects using both": [both("torch", "tensorflow"), both("tensorflow", "keras"), both("torch", "jax"), both("torch", "keras")],
})
""")

md(r"""
## 7. Do popular projects use more technologies?
We use the **Spearman** correlation (it works on ranks, so it is robust to the long tail of stars).
""")
code(r"""
rho, p = spearmanr(repos.stars, repos.n_techs)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(repos.stars, repos.n_techs, s=10, color=BLUE, alpha=0.35, linewidths=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("stars (log)"); ax.set_ylabel("technologies (log)")
ax.set_title(f"Stars vs number of technologies (Spearman rho = {rho:.2f})")
save(fig, "03_stars_vs_techs")
print(f"Spearman rho = {rho:.3f}, p-value = {p:.2g}")
""")

md(r"""
## 8. Save the enriched project table for Steps 4-5
We add the `frozen` flag so the next steps can decide what to do with frozen environments.
""")
code(r"""
repos.to_csv(PROC / "repos_eda.csv", index=False)
print("saved", PROC / "repos_eda.csv", repos.shape)
""")

md(r"""
## 9. What we learned (conclusions of the EDA)

**The projects**
- Stars are a long tail: median **314**, but the top 1% have more than 23,000 (max 168k). Any analysis using stars must use **log(stars)**.
- Most projects were created between **2017 and 2023**. Recent projects (2025-2026) are fewer because they haven't had time to reach 100 stars, a bias of our threshold.

**The baskets**
- A typical project uses **13 technologies** (90% use 43 or fewer). The maximum is 350.
- **152 projects (4.1%) have a "frozen" `requirements.txt`** (`pip freeze` dump). Their median basket is **43** vs **13** for the others, so they inflate co-occurrences. Some other giant baskets come from exported conda `environment.yml` files. **Decision for Step 4:** exclude frozen files and the baskets above the 99th percentile (about 127 technologies) from rule mining.
- `requirements.txt` is the main source (57% of projects), then `pyproject.toml` (28%) and `setup.py` (20%).

**The technologies**
- `numpy` is almost universal (**70%**). It will appear in many rules with high confidence but **lift close to 1**. That's why Step 4 must rank rules by **lift**, not only confidence.
- `github-actions` (44%) and `pytest` (32%) show that a large part of the ecosystem is **engineered software** (tests, CI), not only research code.

**First signs of "used together"** (the heatmap shows 3 clear blocks)
1. **Scientific Python stack:** numpy, scipy, matplotlib, pandas, scikit-learn, tqdm
2. **Software-engineering stack:** pytest, pytest-cov, github-actions, pre-commit, ruff, black, sphinx, readthedocs
3. **Deep learning / vision stack:** torch, torchvision, pillow, opencv (+ transformers, einops)

The strongest pairs: numpy-scipy (J=0.51), github-actions-pytest (0.49), torch-torchvision (0.47).

**Change over time**
- **PyTorch overtook TensorFlow in 2018.** It's used by 9% of 2016 projects and by about 60% since 2022, while TensorFlow fell from 32% (2017) to about 5%. Keras followed TensorFlow down; JAX stays a niche (about 4%).
- The frameworks are mostly **substitutes, not complements**: only 150 projects use both torch and tensorflow.

**Popularity**
- Popular projects use slightly more technologies, but the link is weak (**Spearman rho = 0.13**). The technology stack doesn't explain popularity.

These three blocks and the torch/tensorflow split are hypotheses that Steps 4 (association rules) and 5 (clustering) will test formally.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "datamining-github", "display_name": "Python (datamining-github)", "language": "python"}
nbf.write(nb, out)
print("written", out)
