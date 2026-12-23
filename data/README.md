# data/

Local working data for the RAG proof of concept.

| Path | Contents | In Git? |
|---|---|---|
| `corpus/real/` | Real public documents, saved by hand in a browser | No (gitignored; only `.gitkeep`) |
| `corpus/synthetic/` | Synthetic documents written by you | Yes |
| `qdrant/` | Embedded Qdrant vector store (created by ingestion) | No, local only |
| `cache/` | Embedding cache keyed by chunk hash (created by ingestion) | No, local only |

`qdrant/` and `cache/` are rebuilt from the corpus at any time, so deleting them is safe.
See [`corpus/README.md`](corpus/README.md) for how to add documents, and
[`../docs/data-management.md`](../docs/data-management.md) for scope tags, versioning, the
manifest and the audit.
