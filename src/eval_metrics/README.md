# 확장 평가 지표

완료된 검색 실행 디렉터리에 저장된 top-k 결과, exact 정답, 배치별 시간으로 추가 지표를 계산한다. 새 검색은 필요 없다. [기본 평가](../evaluate.py)와 겹치는 Recall@k, QPS, 배치 지연은 같은 정의를 따른다.

## 실행

```bash
python src/eval_metrics results/cpu-<run-id> --k 1 10 100     # 저장소에서
python evaluation/eval_metrics . --k 1 10 100                 # ZIP을 푼 실행 디렉터리에서
```

결과는 실행 디렉터리의 `metrics/extended/k-1-10-100/`에 생성된다. Python 3.11과 `evaluation/requirements.txt`의 패키지를 사용한다.

| 옵션 | 기본값 | 내용 |
|---|---|---|
| `--k` | 실행 설정의 `eval_k` | 평가 깊이. 저장 깊이 이내의 정수 |
| `--depths` | 저장 깊이 | Recall k@R의 R |
| `--eps` | 0.01 0.1 | 점수 허용 오차 ε |
| `--delta` | 0.5 0.9 1.0 | Robustness-δ@K의 recall 하한 δ |
| `--rbo-p` | 0.9 | RBO의 지속 확률 p |
| `--limit-ms`, `--limit-stat` | 1 5 10 50 100, `p95` | 배치 지연 한도와 한도에 적용할 통계 |
| `--recall-targets` | 0.8 0.9 0.95 0.99 | 운영점의 recall 하한 |
| `--qps-targets` | 없음 | 운영점의 QPS 하한 |
| `--per-query` | 꺼짐 | 쿼리별 값을 `quality_by_query.parquet`로 저장 |

## 결과 파일

조건은 `device`, `dataset_size`, `method`, `batch_size`, `threads`, `ef_search`, `nprobe`의 조합이다. 반복은 조건별로 평균한다.

| 파일 | 행 | 내용 |
|---|---|---|
| `quality.csv` | 조건 × k | exact 검색과의 일치도 |
| `exposure.csv` | 조건 × k | 반환 목록에 노출된 item의 분포. `method=exact` 행은 크기별 exact 정답의 값 |
| `serving.csv` | 조건 | 처리량, 지연, 탐색 비용 |
| `latency_limit.csv` | 인덱스 설정 × 지연 한도 | 한도를 지키면서 QPS가 가장 높은 배치 크기 |
| `operating_points.csv` | 방법 × 배치 × k × 목표 | 목표를 만족하는 설정 중 가장 좋은 측정점 |
| `quality_by_query.parquet` | 조건 × 반복 × k × 쿼리 | `--per-query`를 지정한 경우 |
| `settings.json` | | 계산에 사용한 옵션 |

## 검색 품질: `quality.csv`

기준은 CPU FlatIP의 exact top-k다. 모든 값은 exact 검색 결과와의 일치도이며 추천 정확도를 나타내지 않는다. 각 지표는 쿼리별로 계산한 뒤 평균한다.

| 열 | 정의 | 출처 |
|---|---|---|
| `recall` | exact top-k 중 반환 top-k에 포함된 비율 | 기본 평가 |
| `recall_in_R` | exact top-k 중 반환 top-R에 포함된 비율 (Recall k@R) | [1] |
| `top1` | exact 1위 item이 반환 top-k에 있는 쿼리의 비율 | [1] |
| `mrr` | exact 1위 item의 반환 순위의 역수. top-k 밖이면 0 | |
| `ndcg` | exact 순위 1..k에 관련도 k..1을 부여한 nDCG@k | [2] |
| `rbo` | 두 top-k 목록의 외삽 rank-biased overlap | [3] |
| `recall_eps_ε` | 반환 top-k 중 점수가 `s_k − ε·abs(s_k)` 이상인 비율. `s_k`는 exact k번째 점수 | [4] |
| `score_loss` | (exact top-k 점수 합 − 반환 top-k 점수 합) / exact top-k 점수 절댓값의 합 | [4] |
| `robust_δ` | 쿼리별 recall이 δ 이상인 쿼리의 비율 (Robustness-δ@K) | [5] |
| `zero_hit` | 쿼리별 recall이 0인 쿼리의 비율 | |
| `recall_min`, `recall_p05`, `recall_p50` | 쿼리별 recall의 최솟값과 분위수 | |
| `unfilled` | 반환 슬롯 중 `-1`의 비율 | |

- FlatIP, HNSW, IVF-Flat은 원본 벡터로 점수를 계산하므로 두 목록에 함께 있는 item의 순서는 exact와 같다. `mrr`, `ndcg`, `rbo`의 차이는 빠진 item의 순위에서 나온다.
- IVF-PQ는 압축 코드로 계산한 근사 점수 순으로 반환하므로 순서도 달라질 수 있다. `recall_eps_ε`와 `score_loss`는 반환된 근사 점수 대신 exact 정답에 기록된 실제 점수를 사용한다. 저장된 exact 깊이 밖의 item은 실제 점수를 알 수 없어 그 상한인 exact 마지막 순위의 점수로 둔다. 이 경우 `recall_eps_ε`는 상한, `score_loss`는 하한이 된다.
- `recall`은 item ID의 일치로 센다. k번째 경계에서 점수가 float32 반올림 수준으로 같은 item이 있으면 exact 검색의 `recall`도 1보다 작을 수 있다. `recall_eps_ε`는 이 경우를 일치로 센다.
- `recall_eps_ε`와 `score_loss`는 [4]의 (1+ε)-근사 recall과 상대 오차를 내적 점수에 맞게 옮긴 것이다.

## 노출 분포: `exposure.csv`

모든 쿼리의 반환 top-k를 합쳐, 후보 item `dataset_size`개가 노출된 횟수의 분포를 요약한다.

| 열 | 정의 | 출처 |
|---|---|---|
| `distinct_items`, `coverage` | 한 번 이상 노출된 item 수와 후보 대비 비율 | [6] |
| `entropy_bits` | 노출 분포의 Shannon 엔트로피 | |
| `gini` | 전체 후보에 대한 노출 횟수의 Gini 계수 | [6] |
| `top10_share` | 가장 많이 노출된 item 10개가 차지한 슬롯의 비율 | |
| `hub_skewness` | 전체 후보에 대한 노출 횟수(k-occurrence)의 왜도 | [7] |
| `popularity_mean`, `popularity_median` | 노출된 item의 positive 사용자 수 | |
| `found_popularity_median`, `missed_popularity_median` | exact top-k 중 반환된 item과 빠진 item의 positive 사용자 수 중앙값 | |

- 인기도 열은 실행 디렉터리에 `mappings/items.parquet`가 있을 때 계산한다.
- `gini`는 쿼리 수 × k가 후보 수보다 훨씬 작으면 1에 가까워진다. 같은 크기와 k 안에서 방법 간 비교에 사용한다.

## 처리량과 지연: `serving.csv`

| 열 | 정의 |
|---|---|
| `qps`, `per_query_ms`, `batch_ms_mean`, `batch_ms_p50/p95/p99` | 기본 평가와 같은 정의 |
| `batch_ms_p999`, `batch_ms_max`, `batch_ms_cv`, `tail_ratio` | 배치 지연의 99.9 분위수, 최댓값, 변동 계수, p99/p50 |
| `p95_supported`, `p99_supported`, `p999_supported` | 측정된 배치 수가 20, 100, 1,000 이상인지 여부 |
| `qps_repeat_min`, `qps_repeat_max`, `qps_repeat_cv` | 반복별 QPS의 범위와 변동 계수 |
| `ns_per_candidate` | 쿼리 하나가 후보 item 하나에 쓴 시간 |
| `speedup_vs_exact` | 같은 크기·배치·스레드의 FlatIP 대비 QPS |
| `batching_gain` | 같은 인덱스 설정의 최소 배치 대비 QPS |
| `thread_speedup`, `thread_efficiency` | 최소 스레드 수 대비 QPS와, 이를 스레드 수 비율로 나눈 값 |
| `distances_per_query`, `hops_per_query`, `scanned_fraction` | 쿼리당 거리 계산 횟수, 그래프 이동 횟수, 거리 계산 횟수 / 후보 수 |

- 분위수는 측정된 배치 지연에서 구한다. 쿼리 1,024개와 반복 3회에서 배치 512의 표본은 6개다. `*_supported`가 `False`인 분위수는 최댓값에 가까운 보간값이다.
- 탐색 비용은 `trial.json`에 `search_stats`가 있는 실행에서 채워진다. HNSW는 FAISS의 `hnsw_stats`를 사용하고, FlatIP는 후보 수와 같다. CPU의 IVF-Flat과 IVF-PQ는 FAISS의 `indexIVF_stats`가 센 스캔 항목 수에 쿼리마다 비교하는 centroid 수 `nlist`를 더한다. IVF-PQ의 스캔은 압축 코드에 대한 근사 계산이다. 이 값은 하드웨어와 무관하다 [4].

## 지연 한도: `latency_limit.csv`

인덱스 설정마다 배치 지연이 한도 이하인 배치 크기 중 QPS가 가장 높은 것을 고른다. 지연 한도 아래에서 배치 크기를 정하는 서빙 방식의 기준이다 [8]. 한도를 만족하는 배치가 없으면 값이 비어 있다.

## 운영점: `operating_points.csv`

방법, 크기, 배치, 스레드, k마다 검색 파라미터(`ef_search`, `nprobe`)를 바꾼 측정점 중에서 고른다.

| `criterion` | 내용 | 출처 |
|---|---|---|
| `qps_at_recall` | recall이 `target` 이상인 설정 중 최대 QPS | [9] |
| `recall_at_qps` | QPS가 `target` 이상인 설정 중 최대 recall | [9] |

측정된 설정만 사용하며 보간하지 않는다. 검색 파라미터가 하나뿐인 실행에서는 그 한 점의 통과 여부가 된다.

## 파라미터 스윕

검색 파라미터와 스레드 수는 같은 인덱스를 재사용한다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
python src/search.py configs/cpu-efsearch.json --out results/cpu-efsearch
python src/evaluate.py results/cpu-efsearch
python src/eval_metrics results/cpu-efsearch --k 1 10 100
```

[`cpu-efsearch.json`](../../configs/cpu-efsearch.json)은 `efSearch` 100~3200을, [`cpu-threads.json`](../../configs/cpu-threads.json)은 스레드 1~32개를, [`cpu-ivf.json`](../../configs/cpu-ivf.json)은 IVF-Flat과 IVF-PQ의 `nprobe` 1~256을 측정한다. FAISS HNSW는 `max(efSearch, k)`개의 후보를 유지하므로 top-100 검색에서 100 미만의 `efSearch`는 100과 같다.

## 다루지 않는 것

- **추천 정확도.** 모델이 모든 positive로 학습되어 held-out 정답이 없다. HitRate@k나 정답 item 기준 nDCG@k에는 학습·평가 분할이 필요하다.
- **전력과 비용.** [9]의 Joule/query와 비용 지표에는 전력 측정이 필요하다.

## 참고 문헌

1. Jégou, Douze, Schmid. Product Quantization for Nearest Neighbor Search. TPAMI 2011.
2. Järvelin, Kekäläinen. Cumulated Gain-Based Evaluation of IR Techniques. TOIS 2002.
3. Webber, Moffat, Zobel. A Similarity Measure for Indefinite Rankings. TOIS 2010.
4. Aumüller, Bernhardsson, Faithfull. ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms. Information Systems 2020.
5. Wang et al. Towards Robustness: A Critique of Current Vector Database Assessments. arXiv:2507.00379, 2025.
6. Adomavicius, Kwon. Improving Aggregate Recommendation Diversity Using Ranking-Based Techniques. TKDE 2012.
7. Radovanović, Nanopoulos, Ivanović. Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data. JMLR 2010.
8. Crankshaw et al. Clipper: A Low-Latency Online Prediction Serving System. NSDI 2017.
9. Simhadri et al. Results of the NeurIPS'21 Challenge on Billion-Scale Approximate Nearest Neighbor Search. PMLR 176, 2022.
