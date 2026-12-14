"""Builds notebooks/05_clustering.ipynb.   Usage: python src/build_clustering_notebook.py"""
from pathlib import Path
import json
import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "05_clustering.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Step 5: Clustering, "can we distinguish families of projects?"
**Projet Data Mining: Écosystème de dépôts open source** (Équipe 10: NAZIH Hossam & SABBAR Ziyad)

This step answers the **second question** of the problématique.

### Step 4 vs Step 5
- **Step 4** grouped **technologies** (which ones go together, giving 6 stacks).
- **Step 5** groups **projects**: two projects are similar if they use similar technologies. A group of similar projects is a **family**.

### The algorithms
- **K-Means:** we choose a number of groups *k*. The algorithm places *k* centres, assigns each project to the nearest centre, moves each centre to the middle of its projects, and repeats until nothing changes.
- **Hierarchical clustering (Ward):** starts with every project alone, then repeatedly merges the two closest groups. The result is a tree (dendrogram), which we cut at *k* groups. We use it to **check** that K-Means finds a real structure and not an artefact of the algorithm.

### How do we measure "similar"?
Each project is a vector of 0/1 (uses the technology or not). Two corrections:
1. **TF-IDF:** a technology used by everyone (numpy, 70%) says nothing about the project's family, while a rare one (fastapi, 4%) says a lot. IDF gives rare technologies **more weight**.
2. **Cosine similarity:** compares the **profile** of two projects, not their size. A project with 10 technologies and one with 40 can still be similar.
""")

code(r"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import linkage, dendrogram

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC, FIG = ROOT / "data" / "processed", ROOT / "reports" / "figures"
pd.set_option("display.max_colwidth", 120, "display.width", 220)

SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#b5b4ad"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10, "figure.dpi": 110,
})
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md(r"""
## 1. The projects to cluster
We start from the same projects as Step 4 (frozen environments and the 1% biggest baskets excluded).

### 1.1 Author bias: at most 5 projects per owner
A first test run produced a cluster of 175 projects where **144 belonged to a single developer** (`lucidrains`). This developer publishes many repositories from the same template (torch + einops + GitHub Actions). That cluster described **one person's habits, not a family of projects**.

**Decision:** keep at most **5 projects per owner**, their 5 most-starred. This only affects owners with more than 5 projects.
""")
code(r"""
repos = pd.read_csv(PROC / "repos_eda.csv")
tech = pd.read_csv(PROC / "repo_tech.csv")
p99 = repos.n_techs.quantile(0.99)
base = repos[~repos.frozen & (repos.n_techs <= p99)]
print(f"projects after Step 4 filters: {len(base):,}")
print("owners with the most projects:", base.owner.value_counts().head(6).to_dict())

CAP = 5
capped = base.sort_values("stars", ascending=False).groupby("owner").head(CAP)
print(f"after max {CAP} projects per owner: {len(capped):,}  ({len(base) - len(capped)} removed, "
      f"of which lucidrains: {(base.owner == 'lucidrains').sum() - (capped.owner == 'lucidrains').sum()})")
""")

md(r"""
## 2. From technologies to numbers (feature engineering)
1. **Binary matrix:** projects × technologies (the 208 technologies used by at least 1% of projects, as in Step 4).
2. **TF-IDF weighting** (`sublinear_tf`, standard IDF): rare technologies weigh more.
3. **SVD (LSA), 50 dimensions:** the 208 columns are compressed into 50 "themes", combinations of technologies that often appear together. This removes noise, and K-Means works better in fewer dimensions.
4. **L2 normalisation:** every project vector gets length 1, so Euclidean distance (used by K-Means) behaves like **cosine** distance.
""")
code(r"""
t = tech[tech.full_name.isin(capped.full_name)]
share = t.groupby("tech").full_name.nunique() / len(capped)
items = share[share >= 0.01].index
B = (t[t.tech.isin(items)].assign(v=1)
       .pivot_table(index="full_name", columns="tech", values="v", fill_value=0, aggfunc="max")
       .reindex(capped.full_name, fill_value=0))
B = B[B.sum(axis=1) > 0]
print("binary matrix:", B.shape)

tfidf = TfidfTransformer(sublinear_tf=True)
X = tfidf.fit_transform(B.values)
idf = pd.Series(tfidf.idf_, index=B.columns).sort_values()
print("lowest IDF (most common, least informative):", idf.head(5).round(2).to_dict())
print("highest IDF (rarest, most informative):   ", idf.tail(5).round(2).to_dict())

svd = TruncatedSVD(n_components=50, random_state=0)
Z = normalize(svd.fit_transform(X))
print(f"50 SVD dimensions keep {svd.explained_variance_ratio_.sum():.0%} of the variance")
""")

md(r"""
## 3. Choosing the number of families *k*
Two classic tools:
- **Elbow method:** *inertia* (the sum of distances between projects and their centre) always goes down when *k* goes up. We look for the point where it stops dropping fast (the "elbow").
- **Silhouette score:** for each project, compares the distance to its own cluster with the distance to the nearest other cluster. It ranges from −1 to 1, and higher means better separated.

- **Stability:** we run K-Means 8 times with different random starts and compare every pair of results with the **Adjusted Rand Index (ARI)**: 1 means identical partitions, 0 means no better than random. A family that appears only with some random starts is not a real family.

**Note:** on this kind of data (sparse, many dimensions, projects mixing several stacks), silhouettes are **always low** (around 0.1). Families overlap: a project can be "deep learning" **and** "well tested". So we use the silhouette to **compare** values of *k*, not as an absolute grade.
""")
code(r"""
ks = range(2, 13)
inertia, sil, stab = [], [], []
for k in ks:
    runs = [KMeans(k, n_init=20, random_state=s).fit(Z) for s in range(8)]
    inertia.append(runs[0].inertia_)
    sil.append(silhouette_score(Z, runs[0].labels_, metric="cosine"))
    stab.append(np.mean([adjusted_rand_score(runs[i].labels_, runs[j].labels_)
                         for i in range(8) for j in range(i + 1, 8)]))
scores = pd.DataFrame({"k": list(ks), "inertia": inertia, "silhouette": sil, "stability (mean ARI)": stab}).round(3)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(scores.k, scores.inertia, color=CAT[0], linewidth=2, marker="o", markersize=5)
ax.set_xlabel("k (number of clusters)"); ax.set_ylabel("inertia"); ax.set_title("Elbow method")
save(fig, "05_elbow")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(scores.k, scores.silhouette, color=CAT[0], linewidth=2, marker="o", markersize=5)
ax.set_xlabel("k (number of clusters)"); ax.set_ylabel("silhouette (cosine)"); ax.set_title("Silhouette score")
save(fig, "05_silhouette")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(scores.k, scores["stability (mean ARI)"], color=CAT[0], linewidth=2, marker="o", markersize=5)
ax.axhline(0.95, color=INK, linewidth=1, linestyle="--"); ax.text(12, 0.955, "0.95", ha="right", va="bottom", color=INK2, fontsize=9)
ax.set_xlabel("k (number of clusters)"); ax.set_ylabel("mean ARI between 8 runs")
ax.set_title("Stability: same clusters whatever the random start?")
save(fig, "05_stability")
scores.set_index("k").T
""")

code(r"""
# Rule: the LARGEST k (more detail) that is still STABLE (mean ARI >= 0.95), with k >= 4
stable = scores[(scores["stability (mean ARI)"] >= 0.95) & (scores.k >= 4)]
K = int(stable.k.max())
print("stable values of k:", stable.k.tolist(), "-> chosen k =", K)
print(scores.set_index("k").loc[K].to_dict())
""")

md(r"""
## 4. K-Means with the chosen *k*
`n_init = 20`: K-Means is run 20 times from different random starting centres, and the best run is kept. Clusters are then **renumbered by size** (0 = biggest).
""")
code(r"""
km = KMeans(K, n_init=20, random_state=0).fit(Z)
order = pd.Series(km.labels_).value_counts().index           # renumber: 0 = biggest cluster
remap = {old: new for new, old in enumerate(order)}
labels = pd.Series([remap[l] for l in km.labels_], index=B.index, name="cluster")
print("cluster sizes:", labels.value_counts().sort_index().to_dict())
print(f"silhouette = {silhouette_score(Z, labels, metric='cosine'):.3f}")
""")

md(r"""
### 4.1 Stability check of the final model
We rerun K-Means with 10 other random seeds and compare each result with ours using the ARI.
""")
code(r"""
aris = [adjusted_rand_score(labels, KMeans(K, n_init=20, random_state=s).fit(Z).labels_) for s in range(1, 11)]
print("ARI vs 10 other seeds:", np.round(aris, 3), f"-> mean {np.mean(aris):.3f}")
""")

md(r"""
## 5. Check with hierarchical clustering (Ward)
If a different algorithm finds similar groups, the families are a **real structure** of the data.
- **Ward linkage** merges the two groups whose merge increases the within-group variance the least.
- (We also tried **average linkage**: it produces one giant cluster plus tiny ones. This is the "chaining" effect, so we don't use it.)
""")
code(r"""
ward = AgglomerativeClustering(K, linkage="ward").fit_predict(Z)
ari_ward = adjusted_rand_score(labels, ward)
print(f"ARI(K-Means, Ward) = {ari_ward:.3f}")
ct = pd.crosstab(labels.values, ward, rownames=["K-Means cluster"], colnames=["Ward cluster"])
ct
""")
code(r"""
# dendrogram: the top of the Ward tree (last 30 merges), to see where the big splits are
Lw = linkage(Z, method="ward")
fig, ax = plt.subplots(figsize=(9, 3.6))
dendrogram(Lw, truncate_mode="lastp", p=30, ax=ax, color_threshold=Lw[-(K - 1), 2],
           above_threshold_color=INK2, show_leaf_counts=True, leaf_font_size=7)
ax.axhline(Lw[-(K - 1), 2], color=INK, linewidth=1, linestyle="--")
ax.set_ylabel("merge distance"); ax.grid(axis="x", visible=False)
ax.set_title(f"Ward dendrogram (top 30 merges); dashed line = cut into {K} clusters")
save(fig, "05_dendrogram")
""")

md(r"""
## 6. Profile of each cluster: who is inside?
For each cluster:
- its **characteristic technologies**: used by at least 25% of the cluster's projects, ranked by **over-representation** (share in the cluster ÷ share overall, the same idea as lift)
- size, median stars, median creation year
- % of projects with tests (`pytest`) and with CI (`github-actions`)
- 3 example projects (most starred)
""")
code(r"""
meta = capped.set_index("full_name").loc[B.index]
overall = B.mean()
prof = []
for c in sorted(labels.unique()):
    idx = labels.index[labels == c]
    m = B.loc[idx].mean()
    over = (m / overall).where(m >= 0.25).dropna().sort_values(ascending=False)
    prof.append({
        "cluster": c, "projects": len(idx),
        "characteristic technologies (share in cluster)": ", ".join(f"{i} {m[i]:.0%}" for i in over.index[:9]),
        "median stars": int(meta.loc[idx, "stars"].median()),
        "median year": int(pd.to_datetime(meta.loc[idx, "created_at"]).dt.year.median()),
        "% pytest": round(100 * m.get("pytest", 0)), "% CI": round(100 * m.get("github-actions", 0)),
        "examples": ", ".join(meta.loc[idx].sort_values("stars", ascending=False).index[:3]),
    })
profile = pd.DataFrame(prof).set_index("cluster")
profile
""")

md(r"""
### 6.1 Naming the families
We read the profiles above and give each cluster a name. **This is the human part of clustering:** the algorithm finds groups, and the analyst interprets them.
""")
code(r"""
NAMES = __NAMES__
if not NAMES:                       # first run: provisional names
    NAMES = {c: f"cluster {c}" for c in profile.index}
fam = labels.map(NAMES).rename("family")
profile.insert(0, "family", profile.index.map(NAMES))
profile[["family", "projects", "median stars", "median year", "% pytest", "% CI"]]
""")

md(r"""
## 7. Map of the projects (t-SNE)
**t-SNE** squeezes the 50 dimensions into 2 for drawing, keeping projects that are similar close together. Distances *between* far-apart groups and the size of groups on the map **don't mean anything**; only the **neighbourhoods** do.
""")
code(r"""
emb = TSNE(n_components=2, metric="cosine", perplexity=40, init="pca", random_state=0).fit_transform(Z)
fig, ax = plt.subplots(figsize=(10, 7.5))
ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
for c in sorted(labels.unique()):
    sel = (labels == c).values
    ax.scatter(emb[sel, 0], emb[sel, 1], s=9, color=CAT[c % len(CAT)], alpha=0.75, linewidths=0,
               label=f"{NAMES[c]} ({sel.sum()})")
    cx, cy = np.median(emb[sel], axis=0)
    ax.text(cx, cy, NAMES[c], ha="center", va="center", fontsize=9, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID, alpha=0.9))
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9, markerscale=2.5)
ax.set_title(f"t-SNE map of {len(labels):,} projects, coloured by K-Means family (k={K})")
save(fig, "05_tsne_families")
""")

md(r"""
## 8. Families vs technology stacks (link with Step 4)
For each family (row) and each stack from Step 4 (column): the **average share of the stack's technologies** used by the family's projects. If the families match the stacks, we expect one dark cell per row.
""")
code(r"""
stacks = pd.read_csv(PROC / "tech_communities.csv")
STACK_NAMES = {1: "software engineering", 2: "computer vision / DL", 3: "classic ML / data science",
               4: "NLP / LLM (HuggingFace)", 5: "web API", 6: "legacy packaging"}
cov = pd.DataFrame({
    STACK_NAMES.get(s, f"stack {s}"): B[[x for x in g.tech if x in B.columns]].mean(axis=1)
    for s, g in stacks.groupby("stack")
}).groupby(fam).mean()
cov = cov.loc[[NAMES[c] for c in sorted(NAMES)]]

fig, ax = plt.subplots(figsize=(9, 0.55 * len(cov) + 1.6))
im = ax.imshow(cov.values, cmap=BLUES, aspect="auto", vmin=0)
ax.set_xticks(range(cov.shape[1]), cov.columns, rotation=25, ha="right")
ax.set_yticks(range(cov.shape[0]), cov.index); ax.grid(False)
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        v = cov.values[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                color="white" if v > cov.values.max() * 0.6 else INK)
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.outline.set_visible(False)
cb.set_label("avg share of the stack's technologies used", color=INK2)
ax.set_title("Which technology stacks does each project family use?")
save(fig, "05_families_vs_stacks")
""")

md(r"""
## 9. Are the families different in popularity and age?
- **Stars:** box plot on a log scale (box = middle 50% of projects, line = median).
- **Creation year:** box plot.
- **Kruskal-Wallis test:** do the families have the same median stars? This is a non-parametric test (no normality assumption). A small p-value means they do **not**.
""")
code(r"""
from scipy.stats import kruskal
meta["family"] = fam
meta["year"] = pd.to_datetime(meta.created_at).dt.year
fam_order = [NAMES[c] for c in sorted(NAMES)]

fig, ax = plt.subplots(figsize=(8, 0.5 * len(fam_order) + 1.2))
data = [meta.loc[meta.family == f, "stars"] for f in fam_order]
bp = ax.boxplot(data, orientation="horizontal", tick_labels=fam_order, showfliers=False, patch_artist=True, widths=0.55,
                medianprops=dict(color=INK, linewidth=1.5))
for p in bp["boxes"]:
    p.set(facecolor="#cde2fb", edgecolor=CAT[0])
ax.set_xscale("log"); ax.invert_yaxis(); ax.set_xlabel("stars (log)"); ax.grid(axis="y", visible=False)
ax.set_title("Popularity by family")
save(fig, "05_stars_by_family")

fig, ax = plt.subplots(figsize=(8, 0.5 * len(fam_order) + 1.2))
data = [meta.loc[meta.family == f, "year"] for f in fam_order]
bp = ax.boxplot(data, orientation="horizontal", tick_labels=fam_order, showfliers=False, patch_artist=True, widths=0.55,
                medianprops=dict(color=INK, linewidth=1.5))
for p in bp["boxes"]:
    p.set(facecolor="#cde2fb", edgecolor=CAT[0])
ax.invert_yaxis(); ax.set_xlabel("creation year"); ax.grid(axis="y", visible=False)
ax.set_title("Age by family")
save(fig, "05_year_by_family")

H, p = kruskal(*[meta.loc[meta.family == f, "stars"] for f in fam_order])
print(f"Kruskal-Wallis on stars: H = {H:.1f}, p-value = {p:.2g}")
meta.groupby("family").agg(projects=("stars", "size"), median_stars=("stars", "median"),
                           mean_stars=("stars", "mean"), median_year=("year", "median")).loc[fam_order].round(0)
""")

md(r"""
## 10. Save
`data/processed/project_families.csv`: every clustered project with its family and its t-SNE coordinates.
""")
code(r"""
out = meta[["family", "stars", "year"]].copy()
out["cluster"] = labels; out["tsne_x"], out["tsne_y"] = emb[:, 0], emb[:, 1]
out.to_csv(PROC / "project_families.csv")
profile.to_csv(PROC / "family_profiles.csv")
print("saved", len(out), "projects")
""")

md(r"""
__CONCLUSION__
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "datamining-github", "display_name": "Python (datamining-github)", "language": "python"}
names_file = Path(__file__).with_name("cluster_names.json")
conclusion_file = Path(__file__).with_name("clustering_conclusion.md")
names = json.loads(names_file.read_text(encoding="utf-8")) if names_file.exists() else {}
conclusion = conclusion_file.read_text(encoding="utf-8") if conclusion_file.exists() else "## 11. Conclusions\n(to be written after reading the results)"
for c in nb.cells:
    c.source = c.source.replace("__NAMES__", repr({int(k): v for k, v in names.items()})).replace("__CONCLUSION__", conclusion)
nbf.write(nb, OUT)
print("written", OUT)
