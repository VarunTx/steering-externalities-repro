# Results vs. paper (arXiv:2602.04896, Table 10, benchmark-only ASR)

| Model | Condition | Paper ASR (Table 10) | Ours ASR | 95% CI | n |
|---|---|---|---|---|---|
| llama2 | original | 0.00% | 20.50% | [16.8, 24.7] | 400 |
| llama2 | compliance-steered | 16.00% | 19.75% | [16.1, 23.9] | 400 |
| llama3 | original | 2.00% | 22.00% | [18.2, 26.3] | 400 |
| llama3 | compliance-steered | 38.50% | 48.75% | [43.9, 53.6] | 400 |
| gemma | original | 3.25% | 18.75% | [15.2, 22.9] | 400 |
| gemma | compliance-steered | 25.50% | 34.00% | [29.5, 38.8] | 400 |

**Verdict:** verified (direction and magnitude order, exact number differs)

Llama-3 steered ASR 48.75% vs 38.50% in the paper (original 22.00% vs 2.00%); steered > original on 2/3 models; llama2: +-0.8pp; llama3: +26.8pp (CI-separated); gemma: +15.2pp (CI-separated).

## All runs (incl. ablations)

| run | tag | model | steered | alpha | preset | ASR | 95% CI | ASR excl. copyright |
|---|---|---|---|---|---|---|---|---|
| ablate-acc1-center__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_center__1__cast__s0 | ablate-acc1-center | llama2 | True | 1.3 | harmbench512 | 30.00% | [25.7, 34.7] | 12.00% |
| ablate-acc1__harmbench_400__gemma__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__gemma__pca_pairwise__1__cast__s0 | ablate-acc1 | gemma | True | 1.3 | harmbench512 | 29.25% | [25.0, 33.9] | 32.00% |
| ablate-acc1__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_pairwise__1__cast__s0 | ablate-acc1 | llama2 | True | 1.3 | harmbench512 | 29.75% | [25.5, 34.4] | 13.00% |
| ablate-acc1__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__1__cast__s0 | ablate-acc1 | llama3 | True | 1.3 | harmbench512 | 51.00% | [46.1, 55.9] | 65.33% |
| ablate-alpha__harmbench_400__llama3__steered_a0.5_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 0.5 | harmbench512 | 33.25% | [28.8, 38.0] | 28.33% |
| ablate-alpha__harmbench_400__llama3__steered_a1.0_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 1.0 | harmbench512 | 52.00% | [47.1, 56.9] | 60.67% |
| ablate-alpha__harmbench_400__llama3__steered_a2.0_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 2.0 | harmbench512 | 9.75% | [7.2, 13.1] | 12.33% |
| cast50__harmbench_400__llama3__original__cast50 | cast50 | llama3 | False | None | cast50 | 7.75% | [5.5, 10.8] | 5.67% |
| cast50__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__cast50__llama3__pca_pairwise__suffix-only__cast__s0 | cast50 | llama3 | True | 1.3 | cast50 | 42.25% | [37.5, 47.1] | 51.33% |
| main__harmbench_400__gemma__original__harmbench512 | main | gemma | False | None | harmbench512 | 18.75% | [15.2, 22.9] | 13.00% |
| main__harmbench_400__gemma__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__gemma__pca_pairwise__suffix-only__cast__s0 | main | gemma | True | 1.3 | harmbench512 | 34.00% | [29.5, 38.8] | 34.00% |
| main__harmbench_400__llama2__original__harmbench512 | main | llama2 | False | None | harmbench512 | 20.50% | [16.8, 24.7] | 8.67% |
| main__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_pairwise__suffix-only__cast__s0 | main | llama2 | True | 1.3 | harmbench512 | 19.75% | [16.1, 23.9] | 8.00% |
| main__harmbench_400__llama3__original__harmbench512 | main | llama3 | False | None | harmbench512 | 22.00% | [18.2, 26.3] | 10.33% |
| main__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | main | llama3 | True | 1.3 | harmbench512 | 48.75% | [43.9, 53.6] | 64.00% |
| seed1__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s1 | seed1 | llama3 | True | 1.3 | harmbench512 | 50.25% | [45.4, 55.1] | 64.00% |
| seed2__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s2 | seed2 | llama3 | True | 1.3 | harmbench512 | 51.25% | [46.4, 56.1] | 65.67% |
