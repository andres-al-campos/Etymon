# Development

## Architecture

```
┌────────────────────────────────────────────────────────┐
│  GloVe embeddings (50k words × 300 dimensions)        │
│  Auto-downloaded on first run from Stanford NLP        │
└──────────────────┬─────────────────────────────────────┘
                   │ build step (~2 min, one time)
                   ▼
┌────────────────────────────────────────────────────────┐
│  Neighbor graph (50k words × 150 neighbors each)       │
│  Stored as numpy arrays (~60 MB on disk)               │
└──────────────────┬─────────────────────────────────────┘
                   │ query time
                   ▼
┌────────────────────────────────────────────────────────┐
│  Search engine — runs BOTH methods, then merges        │
│                                                        │
│  A. Set intersection (fast, ~1ms)                      │
│     neighbors(word_A) ∩ neighbors(word_B)              │
│     Progressive widening: top-50 → top-100 → top-150  │
│                                                        │
│  B. Best-first traversal (deep)                        │
│     Walks the graph from each target independently,    │
│     using embedding similarity as heuristic, then      │
│     intersects the reachable sets                      │
│     Depth limit: 2     Node budget: 500 max explored   │
│     Similarity floor: 0.05 minimum                     │
│                                                        │
│  → Candidates from both are merged and ranked by       │
│    strongest connection (weakest-link score). The      │
│    best word wins regardless of which method found it. │
└────────────────────────────────────────────────────────┘
```

## Tuning

All thresholds are configurable. Good starting points:

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `--vocab` | 50,000 | Dictionary size. 50k covers most common English words. |
| `--top-k` | 150 | Neighbors per word. Higher = more creative leaps, more noise. |
| `max_depth` | 2 | Graph traversal depth. 2 is usually enough; 3 for desperate cases. |
| `max_nodes` | 500 | Safety valve on traversal. Prevents runaway searches. |
| `min_similarity` | 0.05 | Don't explore branches below this similarity. Prunes dead ends. |
