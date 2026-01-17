# Advanced PyTorch Techniques & Applications (Packt) — Recommender Systems Module

### Latest Run (Baseline MF)
- Precision@10: 0.0205
- Recall@10: 0.2050
- Eval protocol: 1 positive + 100 negatives / user

Hands-on recommender systems mini-project in PyTorch.
Goal: build a simple RecSys pipeline end-to-end (dataset → model → train → evaluate),
then improve it by incorporating user/item information and evaluating with Precision@K / Recall@K.

---

## Module Roadmap (aligned with course)
- [ ] RecSys (101) — core concepts & problem framing
- [ ] Coding 1/4 — Dataset + Model class
- [ ] Coding 2/4 — Training + Evaluation loop
- [ ] Coding 3/4 — Add user & item information (features/metadata)
- [ ] Coding 4/4 — Precision@K & Recall@K
- [ ] Notes — key takeaways & pitfalls

---

## Key Points I’m Emphasizing (Quiz → Code Mapping)

This repo intentionally highlights the following concepts and how they map to implementation choices.

### 1) Movie RecSys — Encoding & Preprocessing (multi)
**Why it matters:** RecSys performance is often won before the model — with clean data and the right representations.

- **One-hot encoding (categorical: userId / itemId / genre)**
  - If you use *ID-based* models (e.g., Matrix Factorization / Two-Tower), userId & itemId are typically:
    - **Label-encoded → Embedding layers** (most common)
  - If you use *feature-based* models (wide & deep / linear baselines), categories can be:
    - **One-hot / multi-hot** (multi-hot for multi-label fields like genres)
  - Repo mapping:
    - `src/recsys/dataset.py` → ID mapping (user2idx/item2idx), optional multi-hot for genre

- **Normalizing ratings**
  - Stabil training for rating prediction:
    - `rating_norm = (rating - mean) / std` (z-score) or `rating_scaled = rating / max_rating` (0–1)
  - Repo mapping:
    - `dataset.py` → rating normalization switch
    - Note: for implicit feedback (click/view), target is usually binary instead of ratings.

- **Removing stop words (text features)**
  - If you use movie descriptions/reviews:
    - stopword removal + tokenization + TF-IDF / embeddings provide extra signal
  - Repo mapping (optional extension):
    - `src/recsys/dataset.py` → `text` pipeline TODO
    - (v2) `src/recsys/model.py` → text tower

✅ **Implementation note:** userId/itemId are usually embeddings (more efficient than one-hot). One-hot is especially useful for *genre*.

---

### 2) Repo clone command
```bash
git clone https://github.com/example/repo.git
```
Repo mapping:
- Setup section below covers clone → venv → install → train.

---

### 3) Autoencoder — component that reconstructs input
**Answer:** Decoder
Repo mapping (future hook):
- `notes/autoencoders.md` — encoder compresses → decoder reconstructs

---

### 4) GAN — generator’s main role
**Answer:** create fake data that is indistinguishable from real data
Repo mapping (future hook):
- `notes/gans.md` — G tries to fool D, D tries to classify real vs fake

---

### 5) GAN training difficulties (multi)
- **Mode collapse**
- **Training instability**
- **Vanishing gradients** (especially when D becomes too strong)

Repo mapping (future hook):
- `notes/gans.md` will include mitigation checklist (WGAN/GP, spectral norm, balanced updates, etc.)

---

## Quickstart

### 1) Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Train
```bash
python -m src.recsys.train --data data/raw/interactions.csv --epochs 5 --lr 1e-3
```

### 3) Evaluate (Precision@K / Recall@K)
```bash
python -m src.recsys.eval --k 10
```

Artifacts:
- checkpoints: `artifacts/checkpoints/`
- reports: `artifacts/reports/`

---

## Project Structure
- `src/recsys/dataset.py` : dataset class, preprocessing, negative sampling (if used)
- `src/recsys/model.py`   : baseline MF (user/item embeddings) + optional feature tower
- `src/recsys/train.py`   : training loop, loss, checkpointing
- `src/recsys/metrics.py` : precision@k, recall@k
- `src/recsys/eval.py`    : ranking/evaluation protocol (candidate set or full ranking)

---

## Experiments Log (fill as you go)
| Run | Model | Loss | Negatives | K | Precision@K | Recall@K | Notes |
|-----|-------|------|-----------|---|-------------|----------|------|
| 001 | MF    | BCE  | 50        | 10|             |          |      |

---

## TODO (later)
- [ ] Add `--rating-norm {none,zscore,minmax}` to training pipeline
- [ ] Add genre multi-hot features (MovieLens genres) as optional input
- [ ] Add text preprocessing (stopwords) as separate optional feature pipeline
- [ ] Add `notes/autoencoders.md` and `notes/gans.md` with crisp summaries

---

## References
Course: "Advanced PyTorch Techniques and Applications" (Packt)
