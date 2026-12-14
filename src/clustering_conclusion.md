## 11. What we learned: answer to question 2, "can we distinguish families of projects?"

**Yes: 6 families**, found by K-Means on TF-IDF + SVD vectors of 3,312 projects (at most 5 per owner).

**Choosing k.** The silhouette is flat between k = 5 and 12 (0.12–0.13, normal for overlapping families), so **stability** decided: k = 4, 5 and 6 give the same clusters whatever the random start (mean ARI ≥ 0.98), while k ≥ 7 is unstable (ARI 0.71–0.85). We took the most detailed stable value, **k = 6** (silhouette 0.125; ARI against 10 other seeds = 0.98).

| family | projects | characteristic technologies | tests / CI | median year | median stars |
|---|---|---|---|---|---|
| **DL research (vision)** | 891 | torch, torchvision, opencv, pillow, tqdm | 8% / 12% | 2021 | 263 |
| **Scientific / classic ML packages** | 797 | setuptools, scikit-learn, pandas, scipy | 18% / 48% | 2019 | 344 |
| **Engineered libraries** | 629 | pytest, pytest-cov, ruff, mypy, pre-commit, sphinx | 93% / 93% | 2020 | 354 |
| **TensorFlow / Keras era** | 406 | tensorflow, keras, h5py | 8% / 10% | 2018 | 278 |
| **LLM / HuggingFace** | 307 | transformers, accelerate, datasets, wandb | 30% / 42% | 2023 | 392 |
| **AI apps & web services** | 282 | fastapi, uvicorn, pydantic, docker, python-dotenv | 50% / 65% | 2023 | 346 |

**What the families tell us**
1. **Two axes separate the projects:** the *domain* (vision, NLP/LLM, tabular ML, web) and the *engineering level* (research code with almost no tests vs libraries that are 93% tested and in CI).
2. **Families are also generations:** TensorFlow/Keras (median 2018) → DL research with PyTorch (2021) → LLM and AI applications (2023). The ecosystem moved from *training models* to *building products on top of models* (web APIs, Docker, environment files).
3. **The families match the technology stacks of Step 4:** LLM family ↔ NLP/LLM stack (39%), AI apps ↔ web API stack (39%), engineered libraries ↔ software-engineering stack, DL research ↔ computer-vision stack. Two different methods (rules on technologies, clustering of projects) give the same picture, which makes the result more credible.
4. **Popularity differs between families** (Kruskal-Wallis p ≈ 10⁻¹⁰): the LLM and AI-app families have the highest median stars, and DL research the lowest. Research code is published with papers but rarely becomes a widely starred tool.

**Validation and limits**
- **Ward hierarchical clustering** only partly agrees with K-Means (ARI = 0.27). It finds the same *cores* (e.g. 662 of the 797 "scientific packages" projects are together in one Ward cluster) but draws different borders. Families overlap, and many projects sit between two families. The t-SNE map shows the same thing: clear cores, blurred borders.
- **Silhouette ≈ 0.13:** the families are real (stable, interpretable, confirmed by Step 4) but **not sharply separated**. It's better to think of them as *tendencies* than as boxes.
- **Author bias** was corrected (max 5 projects per owner). Without it, one developer formed a cluster of their own.
- Only projects with at least 100 stars and a dependency file at the root are covered.
