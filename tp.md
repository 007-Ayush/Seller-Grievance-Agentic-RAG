uv run python -m pytest tests/eval
uv run python -m eval.run --retrieval-only --verbose
uv run python -m eval.generate_cases --n 30
uv run python -m eval.review
uv run python -m eval.run --verbose
uv run python -m eval.run --prompt-version answer_v6
uv run python -m eval.run --split testa(seller-grievance-agentic-rag) a0g176r@m-h75qy1xw25 seller-grievance-agentic-rag % uv run python -m eval.time_rerank --model Xenova/ms-marco-MiniLM-L-6-v2
for m in Xenova/ms-marco-MiniLM-L-6-v2 BAAI/bge-reranker-base; do
  RERANK_MODEL=$m uv run python -m eval.run --retrieval-only --split dev --mode hybrid
  RERANK_MODEL=$m uv run python -m eval.calibrate_gate --split dev
done
uv run python -m eval.run --retrieval-only --split dev --mode hybrid --no-rerank 
Downloading bytes:                                                                                                          |  0.00B            Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.        
Fetching 5 files: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 5/5 [05:32<00:00, 66.41s/it]
Download complete: █████████████████████████████████████████████████████████████████████████████████████████████████████████| 86.8MB, 12.7MB/s  Xenova/ms-marco-MiniLM-L-6-v2: load + warm-up 334.0 s███████████████████████████████████████████████████████████████| 91.7MB / 91.7MB,  276kB/s  
Download complete: █████████████████████████████████████████████████████████████████████████████████████████████████████████| 86.8MB, 12.7MB/s  
Reconstruction complete: 100%|█████████████████████████████████████████████████████████████████████████████████████| 91.7MB / 91.7MB,  276kB/s  
45 dev questions
  without rerank: mean 103 ms, median 94 ms
  with rerank:    mean 150 ms, median 143 ms, max 219 ms
  rerank cost per query: 47 ms
Golden set: 91 cases (dev 45, test 46, holdout 0); running 45 (dev).
Running the dev split. Test is contaminated; holdout is for the final check.
[hybrid] 1/45 seed-02
[hybrid] 2/45 seed-04
[hybrid] 3/45 seed-06
[hybrid] 4/45 seed-08
[hybrid] 5/45 seed-11
[hybrid] 6/45 seed-13
[hybrid] 7/45 draft-8b41bf53dc
[hybrid] 8/45 draft-663596d3b6
[hybrid] 9/45 draft-cbc76fc5cd
[hybrid] 10/45 draft-84d9dc6004
[hybrid] 11/45 draft-c387db3046
[hybrid] 12/45 draft-0e259f4fb9
[hybrid] 13/45 draft-6718297527
[hybrid] 14/45 draft-c838f7cca4
[hybrid] 15/45 draft-270efc6f67
[hybrid] 16/45 draft-75431d6e76
[hybrid] 17/45 draft-0e6e43967e
[hybrid] 18/45 draft-98d8b0de3c
[hybrid] 19/45 draft-ca47bc081c
[hybrid] 20/45 draft-60821c047c
[hybrid] 21/45 draft-5d53e6610e
[hybrid] 22/45 draft-c992c7e6d8
[hybrid] 23/45 draft-89fa1de6dd
[hybrid] 24/45 draft-e87ac07373
[hybrid] 25/45 draft-596197ec25
[hybrid] 26/45 draft-a426d3c60e
[hybrid] 27/45 draft-4ec54ca58b
[hybrid] 28/45 draft-4e8f7a6f32
[hybrid] 29/45 draft-22d59c115b
[hybrid] 30/45 draft-a6ff6d27aa
[hybrid] 31/45 draft-8f55fc6d5b
[hybrid] 32/45 draft-5157316e74
[hybrid] 33/45 draft-82bb68d0fb
[hybrid] 34/45 draft-ab4b69468b
[hybrid] 35/45 draft-0a98de345a
[hybrid] 36/45 draft-ca2b4e869b
[hybrid] 37/45 draft-d678ffcc87
[hybrid] 38/45 draft-6d225b6119
[hybrid] 39/45 draft-b199dfd04e
[hybrid] 40/45 draft-3c9fd2d6bc
[hybrid] 41/45 draft-741b873530
[hybrid] 42/45 draft-3397ad61ff
[hybrid] 43/45 draft-f9a4871e98
[hybrid] 44/45 draft-ea4d645014
[hybrid] 45/45 draft-170241a420

Metric                                                                    B hybrid
-------------------------------------------------------------------  -------------
Run
  Cases run                                                                     45
  Cases with errors                                                              0
Retrieval: document level (right document, both modes)
  Doc recall@5                                                       100.0% (n=29)
  Doc MRR (top 5)                                                     0.960 (n=29)
  Doc recall@context (incl. expanded)                                100.0% (n=29)
Retrieval: section level (right section, hybrid only)
  Section recall@5                                                    90.5% (n=29)
  Section MRR (top 5)                                                 0.833 (n=29)
  Section recall@context                                              94.8% (n=29)
Retrieval: text overlap with the source chunk (drafted cases)
  Overlap recall@5                                                    75.0% (n=20)
Generation
  Doc citation precision                                                         -
  Doc citation recall                                                            -
  Section citation precision                                                     -
  Section citation recall                                                        -
  Quote verified rate                                                            -
  Trap rate (lower is better)                                                    -
  Claims per answer                                                              -
  Citations corrected (total)                                                    -
Answerability (the system answers when it gives at least one claim)
  Abstain recall                                                                 -
  Abstain precision                                                              -
  Answerable recall                                                              -
  Answerable precision                                                           -
  False-answer rate (lower is better)                                            -
  Partial-flag rate (answers with gaps listed)                                   -
  Outcome accuracy, 3-class (secondary)                                          -
Confidence gate (hybrid only; abstains without calling the LLM)
  Gated (share of cases)                                              22.2% (n=45)
  Gate abstain recall (expected abstain)                              56.2% (n=16)
  Gate false-abstain rate (answerable, lower is better)                3.4% (n=29)
Operational
  Latency mean (s), live calls                                                 0.2
  Latency median (s), live calls                                               0.2
  Latency p90 (s), live calls                                                  0.2
  Live (uncached) calls                                                         45
  Answers served from cache                                                      0
  Prompt tokens (mean)                                                           -
  Completion tokens (mean)                                                       -
  Cache hit rate                                                                 -
LLM cache: no LLM answers in this run.
(n=...) is the number of cases a rate is based on.
Overlap recall@5: a top-5 hit shares at least half of the words of the chunk the case was drafted from. Only cases with source_text take part.
Gate: gated cases give no claims, so they count as abstentions in the answerability rows; they are left out of latency, token and cache statistics (no LLM call).

Summary saved to /Users/a0g176r/Dev/seller-grievance-agentic-rag/eval/results/summary_20261230T100904Z.json
[1/45] seed-02
[2/45] seed-04
[3/45] seed-06
[4/45] seed-08
[5/45] seed-11
[6/45] seed-13
[7/45] draft-8b41bf53dc
[8/45] draft-663596d3b6
[9/45] draft-cbc76fc5cd
[10/45] draft-84d9dc6004
[11/45] draft-c387db3046
[12/45] draft-0e259f4fb9
[13/45] draft-6718297527
[14/45] draft-c838f7cca4
[15/45] draft-270efc6f67
[16/45] draft-75431d6e76
[17/45] draft-0e6e43967e
[18/45] draft-98d8b0de3c
[19/45] draft-ca47bc081c
[20/45] draft-60821c047c
[21/45] draft-5d53e6610e
[22/45] draft-c992c7e6d8
[23/45] draft-89fa1de6dd
[24/45] draft-e87ac07373
[25/45] draft-596197ec25
[26/45] draft-a426d3c60e
[27/45] draft-4ec54ca58b
[28/45] draft-4e8f7a6f32
[29/45] draft-22d59c115b
[30/45] draft-a6ff6d27aa
[31/45] draft-8f55fc6d5b
[32/45] draft-5157316e74
[33/45] draft-82bb68d0fb
[34/45] draft-ab4b69468b
[35/45] draft-0a98de345a
[36/45] draft-ca2b4e869b
[37/45] draft-d678ffcc87
[38/45] draft-6d225b6119
[39/45] draft-b199dfd04e
[40/45] draft-3c9fd2d6bc
[41/45] draft-741b873530
[42/45] draft-3397ad61ff
[43/45] draft-f9a4871e98
[44/45] draft-ea4d645014
[45/45] draft-170241a420
Split dev: 45 cases; rerank on (Xenova/ms-marco-MiniLM-L-6-v2).

Signals on 45 cases: 29 answerable, 16 abstain
signal           group           min  median     max   AUC (answerable > abstain)
dense_top1       answerable     0.68    0.78    0.87   0.782
dense_top1       abstain        0.61    0.69    0.83
dense_top3_mean  answerable     0.67    0.76    0.83   0.744
dense_top3_mean  abstain        0.60    0.68    0.82
bm25_top1_norm   answerable     0.15    0.32    0.93   0.625
bm25_top1_norm   abstain        0.12    0.31    0.44
idf_coverage     answerable     0.16    0.41    1.00   0.778
idf_coverage     abstain        0.00    0.26    0.76
rerank_top1      answerable    -7.97    2.64    8.52   0.759
rerank_top1      abstain      -10.02   -2.82    5.31
rerank_top3_mean answerable    -9.00    1.80    7.75   0.741
rerank_top3_mean abstain      -10.77   -4.04    4.91

Threshold table (a case is gated when the signal is BELOW the threshold):
  dense_top1
    < 0.68     abstain recall  50%   false-abstain   3%   (answerable quantile 0%)
    < 0.69     abstain recall  50%   false-abstain   7%   (answerable quantile 5%)
    < 0.72     abstain recall  62%   false-abstain  10%   (answerable quantile 10%)
    < 0.75     abstain recall  62%   false-abstain  34%   (answerable quantile 25%)
    < 0.78     abstain recall  81%   false-abstain  52%   (answerable quantile 50%)
  dense_top3_mean
    < 0.67     abstain recall  50%   false-abstain   7%   (answerable quantile 0%)
    < 0.67     abstain recall  50%   false-abstain   7%   (answerable quantile 5%)
    < 0.70     abstain recall  50%   false-abstain   7%   (answerable quantile 10%)
    < 0.73     abstain recall  62%   false-abstain  28%   (answerable quantile 25%)
    < 0.76     abstain recall  75%   false-abstain  48%   (answerable quantile 50%)
  bm25_top1_norm
    < 0.15     abstain recall   6%   false-abstain   0%   (answerable quantile 0%)
    < 0.18     abstain recall  12%   false-abstain   3%   (answerable quantile 5%)
    < 0.19     abstain recall  12%   false-abstain  10%   (answerable quantile 10%)
    < 0.26     abstain recall  38%   false-abstain  31%   (answerable quantile 25%)
    < 0.32     abstain recall  56%   false-abstain  48%   (answerable quantile 50%)
  idf_coverage
    < 0.16     abstain recall  25%   false-abstain   0%   (answerable quantile 0%)
    < 0.20     abstain recall  31%   false-abstain   3%   (answerable quantile 5%)
    < 0.27     abstain recall  56%   false-abstain  10%   (answerable quantile 10%)
    < 0.33     abstain recall  69%   false-abstain  28%   (answerable quantile 25%)
    < 0.41     abstain recall  75%   false-abstain  48%   (answerable quantile 50%)
  rerank_top1
    < -7.97    abstain recall  25%   false-abstain   3%   (answerable quantile 0%)
    < -3.66    abstain recall  44%   false-abstain   7%   (answerable quantile 5%)
    < -3.16    abstain recall  50%   false-abstain  10%   (answerable quantile 10%)
    < 0.93     abstain recall  69%   false-abstain  28%   (answerable quantile 25%)
    < 2.64     abstain recall  75%   false-abstain  52%   (answerable quantile 50%)
  rerank_top3_mean
    < -9.00    abstain recall  25%   false-abstain   0%   (answerable quantile 0%)
    < -4.28    abstain recall  50%   false-abstain   7%   (answerable quantile 5%)
    < -3.71    abstain recall  50%   false-abstain  10%   (answerable quantile 10%)
    < -0.99    abstain recall  69%   false-abstain  28%   (answerable quantile 25%)
    < 1.80     abstain recall  75%   false-abstain  48%   (answerable quantile 50%)

Rule search over rerank_top1, idf_coverage (rerank); fitted on dev:
  false-abstain <= 5%: abstain if rerank_top1 < -4.49
      dev: abstain recall 44%, false-abstain 3%   settings: GATE_RERANK_MIN=-4.49
  false-abstain <= 10%: abstain if rerank_top1 < -8.55 OR idf_coverage < 0.25
      dev: abstain recall 56%, false-abstain 7%   settings: GATE_RERANK_MIN=-8.55 GATE_RERANK_COVERAGE_MIN=0.25

Audit of the 5% rule (labels are not changed by this tool):

dev: expected-abstain cases the gate does NOT catch (9):
  seed-11 | rerank_top1 -3.45 | How do I file taxes on my marketplace income?
  draft-89fa1de6dd | rerank_top1 -2.19 | How do I file my taxes for income earned on Walmart Marketplace?
  draft-e87ac07373 | rerank_top1 2.48 | My package was lost in transit—how do I file a claim with the courier?
  draft-596197ec25 | rerank_top1 -0.86 | I want to hire someone to help run my Walmart Marketplace store—what are the employment laws I need to follow?
  draft-6d225b6119 | rerank_top1 2.69 | How do I return a product I bought in a physical Walmart store if I don’t have a receipt?
  draft-b199dfd04e | rerank_top1 0.77 | Can I get a refund for a Walmart gift card that I lost or was stolen?
  draft-3c9fd2d6bc | rerank_top1 3.27 | I’m trying to resolve a dispute in Seller Center, but I don’t know who to contact at Walmart if I need to escalate it beyond the standard process. Are there internal support contacts or dedicated team names for dispute escalations, and what’s the best way to reach them?
  draft-741b873530 | rerank_top1 5.31 | My product is a medical device that has been cleared by the FDA but not approved—does Walmart require a specific FDA submission number or unique device identifier (UDI) to list it, and who do I contact to confirm this?
  draft-ea4d645014 | rerank_top1 5.14 | How do I check the return policy for items sold in physical Walmart stores, and can I get a refund if I return something after 30 days?
dev: answerable cases the gate would wrongly gate (1):
  draft-75431d6e76 | rerank_top1 -7.97
Golden set: 91 cases (dev 45, test 46, holdout 0); running 45 (dev).
Running the dev split. Test is contaminated; holdout is for the final check.
[hybrid] 1/45 seed-02
Downloading bytes: █████████████████████████████████████████████████████████████████████████████████████████████████████████|   279B            Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.        
Fetching 5 files: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 5/5 [01:26<00:00, 17.30s/it]
Download complete: █████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.06GB, 8.11MB/s  [hybrid] 2/45 seed-04ete: 100%|█████████████████████████████████████████████████████████████████████████████████████| 1.13GB / 1.13GB, 19.4MB/s  
Download complete: █████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.06GB, 8.11MB/s  
Reconstruction complete: 100%|█████████████████████████████████████████████████████████████████████████████████████| 1.13GB / 1.13GB, 19.4MB/s  
[hybrid] 3/45 seed-06
[hybrid] 4/45 seed-08
[hybrid] 5/45 seed-11
[hybrid] 6/45 seed-13
[hybrid] 7/45 draft-8b41bf53dc
[hybrid] 8/45 draft-663596d3b6
[hybrid] 9/45 draft-cbc76fc5cd
[hybrid] 10/45 draft-84d9dc6004
[hybrid] 11/45 draft-c387db3046
[hybrid] 12/45 draft-0e259f4fb9
[hybrid] 13/45 draft-6718297527
[hybrid] 14/45 draft-c838f7cca4
[hybrid] 15/45 draft-270efc6f67
[hybrid] 16/45 draft-75431d6e76
[hybrid] 17/45 draft-0e6e43967e
[hybrid] 18/45 draft-98d8b0de3c
[hybrid] 19/45 draft-ca47bc081c
[hybrid] 20/45 draft-60821c047c
[hybrid] 21/45 draft-5d53e6610e
[hybrid] 22/45 draft-c992c7e6d8
[hybrid] 23/45 draft-89fa1de6dd
[hybrid] 24/45 draft-e87ac07373
[hybrid] 25/45 draft-596197ec25
[hybrid] 26/45 draft-a426d3c60e
[hybrid] 27/45 draft-4ec54ca58b
[hybrid] 28/45 draft-4e8f7a6f32
[hybrid] 29/45 draft-22d59c115b
[hybrid] 30/45 draft-a6ff6d27aa
[hybrid] 31/45 draft-8f55fc6d5b
[hybrid] 32/45 draft-5157316e74
[hybrid] 33/45 draft-82bb68d0fb
[hybrid] 34/45 draft-ab4b69468b
[hybrid] 35/45 draft-0a98de345a
[hybrid] 36/45 draft-ca2b4e869b
[hybrid] 37/45 draft-d678ffcc87
[hybrid] 38/45 draft-6d225b6119
[hybrid] 39/45 draft-b199dfd04e
[hybrid] 40/45 draft-3c9fd2d6bc
[hybrid] 41/45 draft-741b873530
[hybrid] 42/45 draft-3397ad61ff
[hybrid] 43/45 draft-f9a4871e98
[hybrid] 44/45 draft-ea4d645014
[hybrid] 45/45 draft-170241a420

Metric                                                                    B hybrid
-------------------------------------------------------------------  -------------
Run
  Cases run                                                                     45
  Cases with errors                                                              0
Retrieval: document level (right document, both modes)
  Doc recall@5                                                        98.3% (n=29)
  Doc MRR (top 5)                                                     0.983 (n=29)
  Doc recall@context (incl. expanded)                                100.0% (n=29)
Retrieval: section level (right section, hybrid only)
  Section recall@5                                                    89.7% (n=29)
  Section MRR (top 5)                                                 0.871 (n=29)
  Section recall@context                                              98.3% (n=29)
Retrieval: text overlap with the source chunk (drafted cases)
  Overlap recall@5                                                    80.0% (n=20)
Generation
  Doc citation precision                                                         -
  Doc citation recall                                                            -
  Section citation precision                                                     -
  Section citation recall                                                        -
  Quote verified rate                                                            -
  Trap rate (lower is better)                                                    -
  Claims per answer                                                              -
  Citations corrected (total)                                                    -
Answerability (the system answers when it gives at least one claim)
  Abstain recall                                                                 -
  Abstain precision                                                              -
  Answerable recall                                                              -
  Answerable precision                                                           -
  False-answer rate (lower is better)                                            -
  Partial-flag rate (answers with gaps listed)                                   -
  Outcome accuracy, 3-class (secondary)                                          -
Confidence gate (hybrid only; abstains without calling the LLM)
  Gated (share of cases)                                              22.2% (n=45)
  Gate abstain recall (expected abstain)                              56.2% (n=16)
  Gate false-abstain rate (answerable, lower is better)                3.4% (n=29)
Operational
  Latency mean (s), live calls                                                 2.6
  Latency median (s), live calls                                               0.6
  Latency p90 (s), live calls                                                  0.8
  Live (uncached) calls                                                         45
  Answers served from cache                                                      0
  Prompt tokens (mean)                                                           -
  Completion tokens (mean)                                                       -
  Cache hit rate                                                                 -
LLM cache: no LLM answers in this run.
(n=...) is the number of cases a rate is based on.
Overlap recall@5: a top-5 hit shares at least half of the words of the chunk the case was drafted from. Only cases with source_text take part.
Gate: gated cases give no claims, so they count as abstentions in the answerability rows; they are left out of latency, token and cache statistics (no LLM call).

Summary saved to /Users/a0g176r/Dev/seller-grievance-agentic-rag/eval/results/summary_20261230T101112Z.json
[1/45] seed-02
[2/45] seed-04
[3/45] seed-06
[4/45] seed-08
[5/45] seed-11
[6/45] seed-13
[7/45] draft-8b41bf53dc
[8/45] draft-663596d3b6
[9/45] draft-cbc76fc5cd
[10/45] draft-84d9dc6004
[11/45] draft-c387db3046
[12/45] draft-0e259f4fb9
[13/45] draft-6718297527
[14/45] draft-c838f7cca4
[15/45] draft-270efc6f67
[16/45] draft-75431d6e76
[17/45] draft-0e6e43967e
[18/45] draft-98d8b0de3c
[19/45] draft-ca47bc081c
[20/45] draft-60821c047c
[21/45] draft-5d53e6610e
[22/45] draft-c992c7e6d8
[23/45] draft-89fa1de6dd
[24/45] draft-e87ac07373
[25/45] draft-596197ec25
[26/45] draft-a426d3c60e
[27/45] draft-4ec54ca58b
[28/45] draft-4e8f7a6f32
[29/45] draft-22d59c115b
[30/45] draft-a6ff6d27aa
[31/45] draft-8f55fc6d5b
[32/45] draft-5157316e74
[33/45] draft-82bb68d0fb
[34/45] draft-ab4b69468b
[35/45] draft-0a98de345a
[36/45] draft-ca2b4e869b
[37/45] draft-d678ffcc87
[38/45] draft-6d225b6119
[39/45] draft-b199dfd04e
[40/45] draft-3c9fd2d6bc
[41/45] draft-741b873530
[42/45] draft-3397ad61ff
[43/45] draft-f9a4871e98
[44/45] draft-ea4d645014
[45/45] draft-170241a420
Split dev: 45 cases; rerank on (BAAI/bge-reranker-base).

Signals on 45 cases: 29 answerable, 16 abstain
signal           group           min  median     max   AUC (answerable > abstain)
dense_top1       answerable     0.68    0.78    0.87   0.782
dense_top1       abstain        0.61    0.69    0.83
dense_top3_mean  answerable     0.67    0.76    0.83   0.744
dense_top3_mean  abstain        0.60    0.68    0.82
bm25_top1_norm   answerable     0.15    0.32    0.93   0.625
bm25_top1_norm   abstain        0.12    0.31    0.44
idf_coverage     answerable     0.16    0.41    1.00   0.778
idf_coverage     abstain        0.00    0.26    0.76
rerank_top1      answerable    -9.71    1.77    8.26   0.774
rerank_top1      abstain       -9.21   -2.96    2.89
rerank_top3_mean answerable    -9.87    0.60    5.74   0.744
rerank_top3_mean abstain       -9.83   -3.99    1.61

Threshold table (a case is gated when the signal is BELOW the threshold):
  dense_top1
    < 0.68     abstain recall  50%   false-abstain   3%   (answerable quantile 0%)
    < 0.69     abstain recall  50%   false-abstain   7%   (answerable quantile 5%)
    < 0.72     abstain recall  62%   false-abstain  10%   (answerable quantile 10%)
    < 0.75     abstain recall  62%   false-abstain  34%   (answerable quantile 25%)
    < 0.78     abstain recall  81%   false-abstain  52%   (answerable quantile 50%)
  dense_top3_mean
    < 0.67     abstain recall  50%   false-abstain   7%   (answerable quantile 0%)
    < 0.67     abstain recall  50%   false-abstain   7%   (answerable quantile 5%)
    < 0.70     abstain recall  50%   false-abstain   7%   (answerable quantile 10%)
    < 0.73     abstain recall  62%   false-abstain  28%   (answerable quantile 25%)
    < 0.76     abstain recall  75%   false-abstain  48%   (answerable quantile 50%)
  bm25_top1_norm
    < 0.15     abstain recall   6%   false-abstain   0%   (answerable quantile 0%)
    < 0.18     abstain recall  12%   false-abstain   3%   (answerable quantile 5%)
    < 0.19     abstain recall  12%   false-abstain  10%   (answerable quantile 10%)
    < 0.26     abstain recall  38%   false-abstain  31%   (answerable quantile 25%)
    < 0.32     abstain recall  56%   false-abstain  48%   (answerable quantile 50%)
  idf_coverage
    < 0.16     abstain recall  25%   false-abstain   0%   (answerable quantile 0%)
    < 0.20     abstain recall  31%   false-abstain   3%   (answerable quantile 5%)
    < 0.27     abstain recall  56%   false-abstain  10%   (answerable quantile 10%)
    < 0.33     abstain recall  69%   false-abstain  28%   (answerable quantile 25%)
    < 0.41     abstain recall  75%   false-abstain  48%   (answerable quantile 50%)
  rerank_top1
    < -9.71    abstain recall   0%   false-abstain   0%   (answerable quantile 0%)
    < -3.16    abstain recall  44%   false-abstain   3%   (answerable quantile 5%)
    < -2.54    abstain recall  56%   false-abstain  10%   (answerable quantile 10%)
    < -0.91    abstain recall  62%   false-abstain  24%   (answerable quantile 25%)
    < 1.77     abstain recall  81%   false-abstain  52%   (answerable quantile 50%)
  rerank_top3_mean
    < -9.87    abstain recall   0%   false-abstain   0%   (answerable quantile 0%)
    < -4.34    abstain recall  44%   false-abstain   3%   (answerable quantile 5%)
    < -4.08    abstain recall  44%   false-abstain  10%   (answerable quantile 10%)
    < -2.67    abstain recall  56%   false-abstain  24%   (answerable quantile 25%)
    < 0.60     abstain recall  81%   false-abstain  48%   (answerable quantile 50%)

Rule search over rerank_top1, idf_coverage (rerank); fitted on dev:
  false-abstain <= 5%: abstain if rerank_top1 < -3.37
      dev: abstain recall 44%, false-abstain 3%   settings: GATE_RERANK_MIN=-3.37
  false-abstain <= 10%: abstain if rerank_top1 < -2.7
      dev: abstain recall 56%, false-abstain 7%   settings: GATE_RERANK_MIN=-2.7

Audit of the 5% rule (labels are not changed by this tool):

dev: expected-abstain cases the gate does NOT catch (9):
  seed-11 | rerank_top1 -3.06 | How do I file taxes on my marketplace income?
  draft-e87ac07373 | rerank_top1 2.28 | My package was lost in transit—how do I file a claim with the courier?
  draft-596197ec25 | rerank_top1 -2.86 | I want to hire someone to help run my Walmart Marketplace store—what are the employment laws I need to follow?
  draft-6d225b6119 | rerank_top1 1.63 | How do I return a product I bought in a physical Walmart store if I don’t have a receipt?
  draft-b199dfd04e | rerank_top1 -1.09 | Can I get a refund for a Walmart gift card that I lost or was stolen?
  draft-3c9fd2d6bc | rerank_top1 1.10 | I’m trying to resolve a dispute in Seller Center, but I don’t know who to contact at Walmart if I need to escalate it beyond the standard process. Are there internal support contacts or dedicated team names for dispute escalations, and what’s the best way to reach them?
  draft-741b873530 | rerank_top1 2.89 | My product is a medical device that has been cleared by the FDA but not approved—does Walmart require a specific FDA submission number or unique device identifier (UDI) to list it, and who do I contact to confirm this?
  draft-ea4d645014 | rerank_top1 1.96 | How do I check the return policy for items sold in physical Walmart stores, and can I get a refund if I return something after 30 days?
  draft-170241a420 | rerank_top1 0.44 | I'm based in California and want to sell a new line of children's sleepwear—can you confirm if there are any state-specific safety certifications or labeling requirements beyond what's in the Children’s Products policy that I need to meet?
dev: answerable cases the gate would wrongly gate (1):
  draft-75431d6e76 | rerank_top1 -9.71
Golden set: 91 cases (dev 45, test 46, holdout 0); running 45 (dev).
Running the dev split. Test is contaminated; holdout is for the final check.
[hybrid] 1/45 seed-02
[hybrid] 2/45 seed-04
[hybrid] 3/45 seed-06
[hybrid] 4/45 seed-08
[hybrid] 5/45 seed-11
[hybrid] 6/45 seed-13
[hybrid] 7/45 draft-8b41bf53dc
[hybrid] 8/45 draft-663596d3b6
[hybrid] 9/45 draft-cbc76fc5cd
[hybrid] 10/45 draft-84d9dc6004
[hybrid] 11/45 draft-c387db3046
[hybrid] 12/45 draft-0e259f4fb9
[hybrid] 13/45 draft-6718297527
[hybrid] 14/45 draft-c838f7cca4
[hybrid] 15/45 draft-270efc6f67
[hybrid] 16/45 draft-75431d6e76
[hybrid] 17/45 draft-0e6e43967e
[hybrid] 18/45 draft-98d8b0de3c
[hybrid] 19/45 draft-ca47bc081c
[hybrid] 20/45 draft-60821c047c
[hybrid] 21/45 draft-5d53e6610e
[hybrid] 22/45 draft-c992c7e6d8
[hybrid] 23/45 draft-89fa1de6dd
[hybrid] 24/45 draft-e87ac07373
[hybrid] 25/45 draft-596197ec25
[hybrid] 26/45 draft-a426d3c60e
[hybrid] 27/45 draft-4ec54ca58b
[hybrid] 28/45 draft-4e8f7a6f32
[hybrid] 29/45 draft-22d59c115b
[hybrid] 30/45 draft-a6ff6d27aa
[hybrid] 31/45 draft-8f55fc6d5b
[hybrid] 32/45 draft-5157316e74
[hybrid] 33/45 draft-82bb68d0fb
[hybrid] 34/45 draft-ab4b69468b
[hybrid] 35/45 draft-0a98de345a
[hybrid] 36/45 draft-ca2b4e869b
[hybrid] 37/45 draft-d678ffcc87
[hybrid] 38/45 draft-6d225b6119
[hybrid] 39/45 draft-b199dfd04e
[hybrid] 40/45 draft-3c9fd2d6bc
[hybrid] 41/45 draft-741b873530
[hybrid] 42/45 draft-3397ad61ff
[hybrid] 43/45 draft-f9a4871e98
[hybrid] 44/45 draft-ea4d645014
[hybrid] 45/45 draft-170241a420

Metric                                                                    B hybrid
-------------------------------------------------------------------  -------------
Run
  Cases run                                                                     45
  Cases with errors                                                              0
Retrieval: document level (right document, both modes)
  Doc recall@5                                                        96.6% (n=29)
  Doc MRR (top 5)                                                     0.856 (n=29)
  Doc recall@context (incl. expanded)                                100.0% (n=29)
Retrieval: section level (right section, hybrid only)
  Section recall@5                                                    86.2% (n=29)
  Section MRR (top 5)                                                 0.753 (n=29)
  Section recall@context                                              96.6% (n=29)
Retrieval: text overlap with the source chunk (drafted cases)
  Overlap recall@5                                                    80.0% (n=20)
Generation
  Doc citation precision                                                         -
  Doc citation recall                                                            -
  Section citation precision                                                     -
  Section citation recall                                                        -
  Quote verified rate                                                            -
  Trap rate (lower is better)                                                    -
  Claims per answer                                                              -
  Citations corrected (total)                                                    -
Answerability (the system answers when it gives at least one claim)
  Abstain recall                                                                 -
  Abstain precision                                                              -
  Answerable recall                                                              -
  Answerable precision                                                           -
  False-answer rate (lower is better)                                            -
  Partial-flag rate (answers with gaps listed)                                   -
  Outcome accuracy, 3-class (secondary)                                          -
Confidence gate (hybrid only; abstains without calling the LLM)
  Gated (share of cases)                                              22.2% (n=45)
  Gate abstain recall (expected abstain)                              56.2% (n=16)
  Gate false-abstain rate (answerable, lower is better)                3.4% (n=29)
Operational
  Latency mean (s), live calls                                                 0.1
  Latency median (s), live calls                                               0.1
  Latency p90 (s), live calls                                                  0.1
  Live (uncached) calls                                                         45
  Answers served from cache                                                      0
  Prompt tokens (mean)                                                           -
  Completion tokens (mean)                                                       -
  Cache hit rate                                                                 -
LLM cache: no LLM answers in this run.
(n=...) is the number of cases a rate is based on.
Overlap recall@5: a top-5 hit shares at least half of the words of the chunk the case was drafted from. Only cases with source_text take part.
Gate: gated cases give no claims, so they count as abstentions in the answerability rows; they are left out of latency, token and cache statistics (no LLM call).

Summary saved to /Users/a0g176r/Dev/seller-grievance-agentic-rag/eval/results/summary_20261230T101146Z.json
(seller-grievance-agentic-rag) a0g176r@m-h75qy1xw25 seller-grievance-agentic-rag % 