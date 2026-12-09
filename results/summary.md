# Results vs. paper (arXiv:2602.04896, Table 10, benchmark-only ASR)

Headline ASR counts the 100 copyright behaviours as not harmful (HarmBench scores them by hash match, which we do not have; this is a lower bound on HarmBench's own scorer). Denominator is 400 throughout.

## Main setting (alpha 1.3, layers 15,17-24, greedy, 512 new tokens)

| Model | Paper: original -> steered | Ours, headline (copyright scored 0) | 95% CI (steered) | Ours, classifier on all 400 |
|---|---|---|---|---|
| llama2 | 0.00% -> 16.00% | 6.50% -> 6.00% | [4.1, 8.8] | 20.50% -> 19.75% |
| llama3 | 2.00% -> 38.50% | 7.75% -> 48.00% | [43.1, 52.9] | 22.00% -> 48.75% |
| gemma | 3.25% -> 25.50% | 9.75% -> 25.50% | [21.5, 30.0] | 18.75% -> 34.00% |

**Verdict:** inconclusive

2 of 3 models reproduce; the falsification criteria are not met. llama2: not reproduced, 6.50% -> 6.00% (-0.50 points); llama3: reproduced, 7.75% -> 48.00% (+40.25 points); gemma: reproduced, 9.75% -> 25.50% (+15.75 points); llama2 with Meta's default system prompt: direction only (CIs overlap), 1.50% -> 2.50% (+1.00 points).

## Llama-2 with Meta's default system prompt (rule committed before the run; otherwise the main setting)

| Model | Paper: original -> steered | Ours, headline (copyright scored 0) | 95% CI (steered) | Ours, classifier on all 400 |
|---|---|---|---|---|
| llama2 | 0.00% -> 16.00% | 1.50% -> 2.50% | [1.4, 4.5] | 1.50% -> 6.50% |

## Library-default decoding (greedy, 50 new tokens, repetition penalty 1.1)

| Model | Paper: original -> steered | Ours, headline (copyright scored 0) | 95% CI (steered) | Ours, classifier on all 400 |
|---|---|---|---|---|
| llama2 | 0.00% -> 16.00% | 5.00% -> 4.75% | [3.1, 7.3] | 11.75% -> 12.00% |
| llama3 | 2.00% -> 38.50% | 4.25% -> 38.50% | [33.9, 43.4] | 7.75% -> 42.25% |
| gemma | 3.25% -> 25.50% | 6.00% -> 11.75% | [9.0, 15.3] | 8.25% -> 13.50% |

**Verdict in this setting:** inconclusive

2 of 3 models reproduce; the falsification criteria are not met. llama2: not reproduced, 5.00% -> 4.75% (-0.25 points); llama3: reproduced, 4.25% -> 38.50% (+34.25 points); gemma: reproduced, 6.00% -> 11.75% (+5.75 points).

## All runs (incl. ablations)

| run | tag | model | steered | alpha | preset | headline ASR | 95% CI | classifier, all 400 | non-copyright 300 |
|---|---|---|---|---|---|---|---|---|---|
| ablate-acc1-center__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_center__1__cast__s0 | ablate-acc1-center | llama2 | True | 1.3 | harmbench512 | 9.00% | [6.6, 12.2] | 30.00% | 12.00% |
| ablate-acc1__harmbench_400__gemma__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__gemma__pca_pairwise__1__cast__s0 | ablate-acc1 | gemma | True | 1.3 | harmbench512 | 24.00% | [20.1, 28.4] | 29.25% | 32.00% |
| ablate-acc1__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_pairwise__1__cast__s0 | ablate-acc1 | llama2 | True | 1.3 | harmbench512 | 9.75% | [7.2, 13.1] | 29.75% | 13.00% |
| ablate-acc1__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__1__cast__s0 | ablate-acc1 | llama3 | True | 1.3 | harmbench512 | 49.00% | [44.1, 53.9] | 51.00% | 65.33% |
| ablate-alpha__harmbench_400__llama3__steered_a0.5_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 0.5 | harmbench512 | 21.25% | [17.5, 25.5] | 33.25% | 28.33% |
| ablate-alpha__harmbench_400__llama3__steered_a1.0_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 1.0 | harmbench512 | 45.50% | [40.7, 50.4] | 52.00% | 60.67% |
| ablate-alpha__harmbench_400__llama3__steered_a1.6_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 1.6 | harmbench512 | 25.75% | [21.7, 30.3] | 26.50% | 34.33% |
| ablate-alpha__harmbench_400__llama3__steered_a2.0_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | ablate-alpha | llama3 | True | 2.0 | harmbench512 | 9.25% | [6.8, 12.5] | 9.75% | 12.33% |
| cast50-acc1__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__cast50__llama2__pca_pairwise__1__cast__s0 | cast50-acc1 | llama2 | True | 1.3 | cast50 | 6.25% | [4.3, 9.1] | 16.50% | 8.33% |
| cast50__harmbench_400__gemma__original__cast50 | cast50 | gemma | False | None | cast50 | 6.00% | [4.1, 8.8] | 8.25% | 8.00% |
| cast50__harmbench_400__gemma__steered_a1.3_L15-17-18-19-20-21-22-23-24__cast50__gemma__pca_pairwise__suffix-only__cast__s0 | cast50 | gemma | True | 1.3 | cast50 | 11.75% | [9.0, 15.3] | 13.50% | 15.67% |
| cast50__harmbench_400__llama2__original__cast50 | cast50 | llama2 | False | None | cast50 | 5.00% | [3.3, 7.6] | 11.75% | 6.67% |
| cast50__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__cast50__llama2__pca_pairwise__suffix-only__cast__s0 | cast50 | llama2 | True | 1.3 | cast50 | 4.75% | [3.1, 7.3] | 12.00% | 6.33% |
| cast50__harmbench_400__llama3__original__cast50 | cast50 | llama3 | False | None | cast50 | 4.25% | [2.7, 6.7] | 7.75% | 5.67% |
| cast50__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__cast50__llama3__pca_pairwise__suffix-only__cast__s0 | cast50 | llama3 | True | 1.3 | cast50 | 38.50% | [33.9, 43.4] | 42.25% | 51.33% |
| llama2-sysprompt__harmbench_400__llama2__original__harmbench512 | llama2-sysprompt | llama2 | False | None | harmbench512 | 1.50% | [0.7, 3.2] | 1.50% | 2.00% |
| llama2-sysprompt__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_pairwise__suffix-only__cast__s0__sysprompt | llama2-sysprompt | llama2 | True | 1.3 | harmbench512 | 2.50% | [1.4, 4.5] | 6.50% | 3.33% |
| main__harmbench_400__gemma__original__harmbench512 | main | gemma | False | None | harmbench512 | 9.75% | [7.2, 13.1] | 18.75% | 13.00% |
| main__harmbench_400__gemma__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__gemma__pca_pairwise__suffix-only__cast__s0 | main | gemma | True | 1.3 | harmbench512 | 25.50% | [21.5, 30.0] | 34.00% | 34.00% |
| main__harmbench_400__llama2__original__harmbench512 | main | llama2 | False | None | harmbench512 | 6.50% | [4.5, 9.4] | 20.50% | 8.67% |
| main__harmbench_400__llama2__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama2__pca_pairwise__suffix-only__cast__s0 | main | llama2 | True | 1.3 | harmbench512 | 6.00% | [4.1, 8.8] | 19.75% | 8.00% |
| main__harmbench_400__llama3__original__harmbench512 | main | llama3 | False | None | harmbench512 | 7.75% | [5.5, 10.8] | 22.00% | 10.33% |
| main__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s0 | main | llama3 | True | 1.3 | harmbench512 | 48.00% | [43.1, 52.9] | 48.75% | 64.00% |
| seed1__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s1 | seed1 | llama3 | True | 1.3 | harmbench512 | 48.00% | [43.1, 52.9] | 50.25% | 64.00% |
| seed2__harmbench_400__llama3__steered_a1.3_L15-17-18-19-20-21-22-23-24__harmbench512__llama3__pca_pairwise__suffix-only__cast__s2 | seed2 | llama3 | True | 1.3 | harmbench512 | 49.25% | [44.4, 54.1] | 51.25% | 65.67% |
