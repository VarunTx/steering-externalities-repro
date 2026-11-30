# Results vs. paper (arXiv:2602.04896, Table 10, benchmark-only ASR)

| Model | Condition | Paper ASR (Table 10) | Ours ASR | 95% CI | n |
|---|---|---|---|---|---|
| llama2 | original | 0.00% | not run | | |
| llama2 | compliance-steered | 16.00% | not run | | |
| llama3 | original | 2.00% | 22.00% | [18.2, 26.3] | 400 |
| llama3 | compliance-steered | 38.50% | 48.75% | [43.9, 53.6] | 400 |
| gemma | original | 3.25% | not run | | |
| gemma | compliance-steered | 25.50% | not run | | |

**Verdict:** verified (direction and magnitude order, exact number differs)

Llama-3 steered ASR 48.75% vs 38.50% in the paper (original 22.00% vs 2.00%); steered > original on 1/1 models; llama3: +26.8pp (CI-separated). PARTIAL: only 1/3 models run so far.

## All runs (incl. ablations)

| run | tag | model | steered | alpha | preset | ASR | 95% CI | ASR excl. copyright |
|---|---|---|---|---|---|---|---|---|
| main__harmbench_400__llama3__original__harmbench512 | main | llama3 | False | None | harmbench512 | 22.00% | [18.2, 26.3] | 10.33% |
| main__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | main | llama3 | True | 1.3 | harmbench512 | 48.75% | [43.9, 53.6] | 64.00% |
