# BKMS2_project

Amazon Reviews 2023 Books로 학습한 BPR 임베딩에서 쿼리 배치 크기가 정확 검색과 근사 최근접 이웃 검색의 처리량, 지연 시간, Recall에 어떤 영향을 주는지 측정한다. CPU에서는 FAISS FlatIP, HNSW, IVF-Flat, IVF-PQ와 MIPS→L2 변환을 적용한 HNSW, IVF-Flat을, GPU에서는 FlatIP와 IVF-Flat을 비교한다. 각 비교에서 후보 벡터, 사용자 쿼리, 내적 점수 기준을 공유한다. 논문의 수치와 그림을 다시 만드는 순서는 [논문 실험 재현](#논문-실험-재현)에 정리한다.

## 설치

Linux x86-64에서 Conda, Bash, `curl`, `flock`, `sha256sum`을 사용한다. 저장소 루트에서 아래 명령으로 잠금 파일에 기록된 환경을 생성한다.

```bash
bash scripts/recreate-env.sh amazon-batch-search
```

환경에는 Python 3.11, FAISS 1.9.0, implicit 0.7.2, NumPy 1.26.4가 포함된다. GPU 실행에는 CUDA 12.1 런타임과 호환되는 NVIDIA 드라이버가 필요하다. 의존성 사양을 바꾸려면 [environment.yml](environment.yml)을 수정하고 `conda env create -f environment.yml`로 환경을 생성한다. [Conda 잠금 파일](environment/conda-linux-64.lock) · [pip 잠금 파일](environment/pip-linux-64.lock)

잠금 환경의 FAISS 1.9.0은 glibc 2.32 이상이 필요하다. 더 오래된 호스트(예: Ubuntu 20.04)에서는 [Ubuntu 24.04 컨테이너](environment/ubuntu2404-faiss.def) 안에서 같은 conda 환경을 실행한다. GPU를 쓸 때는 `--nv`를 추가한다.

```bash
apptainer build ubuntu2404-faiss.sif environment/ubuntu2404-faiss.def
conda activate amazon-batch-search
apptainer exec --cleanenv ubuntu2404-faiss.sif env PATH="$CONDA_PREFIX/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 \
    bash scripts/run_config.sh configs/cpu-l2.json --plan
```

## CPU 실행

저장소 루트에서 실행한다. 첫 줄은 실행할 조합과 반복 수를 출력한다.

```bash
conda run -n amazon-batch-search bash scripts/run_cpu.sh --plan
conda run --no-capture-output -n amazon-batch-search bash scripts/run_cpu.sh
```

스크립트는 Books 원본을 다운로드하고 SHA-256을 검증한 뒤 전처리, BPR 학습, exact 정답 생성, 검색, 평가를 수행한다. 준비된 데이터와 모델은 이후 실행에서 재사용한다. 결과는 `results/cpu-<run-id>/`, 실행 로그는 `logs/cpu-<run-id>.log`에 저장한다. 함께 생성되는 `results/cpu-<run-id>.zip`에는 원시 검색 결과, exact 정답, 도서 ID 매핑, 요약 CSV, 독립 재평가 코드가 들어 있다. [CPU 실행 스크립트](scripts/run_cpu.sh)

## 실험 설정

| 설정 | CPU 기본값 |
|---|---|
| 인덱스에 넣는 item 수 | 10K, 50K, 100K, 500K, 1M |
| 배치 크기 | 1, 8, 32, 128, 512 |
| 검색 방법 | FlatIP, HNSW |
| CPU 스레드 | 검색 8개 (OpenMP와 BLAS), 인덱스 구축 1개 |
| HNSW 파라미터 | `M=32`, `efConstruction=200`, `efSearch=200` |
| 반복 | 조건별 3회, 반복당 사용자 쿼리 1,024개, 워밍업 3배치 |
| 검색 결과와 exact 정답의 저장 깊이 | top-100 |
| 검색 품질 | Recall@10, Recall@20 |

기본 CPU 실험은 크기·배치 25쌍에 두 검색 방법을 적용한 **50개 조건, 총 150회 측정**이다. 크기는 10K부터 1M까지 순서대로 증가하며, 각 크기에서 FlatIP 다음에 HNSW를 실행한다. 크기·방법별로 인덱스를 한 번 구축해 재사용하고, 같은 인덱스로 실행할 배치·반복 순서는 고정 시드로 섞는다. 같은 반복 번호에서는 모든 조건이 동일한 쿼리 순서를 공유한다. [CPU 설정](configs/cpu.json)

## 데이터와 임베딩

공식 0-core rating-only Books CSV에서 평점 4점 이상의 고유 사용자–도서 쌍을 positive로 사용한다. Positive 사용자가 많은 도서 100만 권을 선택하고, 시드와 ASIN으로 계산한 해시 순으로 item ID를 배정한다. 최종 데이터는 도서 100만 권, 사용자 약 810만 명, 고유 positive 약 2,005만 쌍이다. [데이터 설정과 SHA-256](configs/dataset.json) · [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) · [고정된 Books 배포본](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/benchmark/0core/rating_only/Books.csv)

전처리한 사용자–도서 CSR로 `implicit`의 CPU BPR 모델을 학습한다. 기본 설정은 잠재 요인 64개, 20 epochs, 8개 학습 스레드이며, item bias를 포함한 65차원 float32 벡터를 생성한다. 벡터는 정규화 없이 내적으로 비교한다. 각 인덱스는 동일한 item 행렬의 처음 N행을 사용하고, 학습 데이터에 positive가 2개 이상인 사용자에서 쿼리를 추출한다. 전처리와 모델의 manifest에는 입력·설정·출력 파일 해시를 기록한다. [BPR 설정](configs/train-full.json) · [implicit BPR 구현](https://github.com/benfred/implicit/blob/v0.7.2/implicit/cpu/bpr.pyx)

## 측정 방식

- **처리량(QPS)**은 처리한 쿼리 수를 측정된 배치 검색 시간의 합으로 나눈 값이다. 배치 지연은 한 검색 호출의 경과 시간이며, 쿼리당 환산 지연은 전체 검색 시간 합을 쿼리 수로 나눈 값이다. 쿼리 준비, 워밍업, 파일 저장은 검색 시간에서 제외한다.
- **Recall@k**는 CPU float32 FlatIP의 exact top-k 중 검색 결과의 top-k에 포함된 비율이다. 크기별 exact 정답은 CPU·GPU에서 공유한다. 이 지표는 내적 검색 결과의 일치율을 나타낸다.
- **인덱스 구축과 메모리**는 검색과 별개로 집계한다. 구축 전후 프로세스 RSS와 프로세스의 누적 최고 RSS를 기록한다. GPU 메모리는 NVML로 읽은 프로세스 점유량 스냅샷이다.

## GPU 실행

준비된 모델이 있으면 검색과 평가 명령부터 실행할 수 있다. 처음부터 실행하려면 아래 명령을 사용한다.

```bash
conda activate amazon-batch-search
bash scripts/download.sh
python src/prepare.py
python src/train.py configs/train-full.json
python src/search.py configs/gpu.json --out results/gpu-run
python src/evaluate.py results/gpu-run
```

기본 설정은 GPU 0에서 FlatIP와 IVF-Flat을 비교한다. IVF-Flat은 `nlist=round(sqrt(N))`, `nprobe=8, 32`를 사용한다. Coarse quantizer는 CPU에서 학습한 뒤 GPU로 이전한다. GPU 검색 시간에는 호스트 입출력 전송과 CUDA 동기화가 포함된다. [GPU 설정](configs/gpu.json) · [FAISS의 GPU 데이터 전송](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU)

## 결과 파일과 재평가

| 실행 디렉터리 내 경로 | 내용 |
|---|---|
| `metrics/k-10-20/summary.csv` | 조건별 QPS, 배치 지연, Recall, 구축 시간·메모리 |
| `metrics/k-10-20/by_repeat.csv` | 반복별 지표, 그룹 내 실행 순번 `trial_order`, 원시 파일의 상대 경로 `trial_path` |
| `metrics/extended/k-10-20/*.csv` | 확장 지표: 순위·점수 기준 일치도, 쿼리별 recall 분포, 노출 분포, 꼬리 지연, 지연 한도, 운영점 |
| `items-N/truth/topk.parquet` | 쿼리별 exact item ID와 점수 |
| `items-N/METHOD/batch-BBBB/repeat-RR/hits.parquet` | 실행 순서의 `query_id`, `batch_no`, item ID와 점수 |
| `items-N/METHOD/batch-BBBB/repeat-RR/latencies.parquet` | 배치 번호, 실제 크기, 시작·종료·경과 시간(ns) |
| `items-N/METHOD/build.json`, 각 반복의 `trial.json` | 인덱스 설정, 실측 스레드, 메모리, 반복 설정과 실행 순번 |
| `run.json`, `dataset.json`, `embedding.json`, `hardware.json` | 실행 설정, 데이터·모델 버전, 소스 해시, 하드웨어·라이브러리 정보 |
| `mappings/items.parquet` | CPU 실행 ZIP의 정수 `item_id`와 도서 ASIN 매핑 |

예를 들어 10K HNSW의 배치 512 기록은 `items-10000/HNSW/batch-0512/`에 모이며, 그 아래에서 3회 반복을 확인할 수 있다. 여러 스레드 수·efSearch·nprobe를 측정하는 설정은 배치와 반복 사이에 해당 파라미터 폴더를 추가한다.

전달용 CPU ZIP을 푼 뒤 실행 디렉터리에서 아래 명령을 사용한다. 재평가에는 Python 3.11과 ZIP에 포함된 Parquet 파일을 사용한다.

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/evaluate.py . --k 5 10 20 50 100
```

결과는 `metrics/k-5-10-20-50-100/`에 생성된다. 보존한 깊이 내에서 1~100의 정수 k를 지정할 수 있다. 반환 순위와 점수는 `query_id`로 exact 정답과 조인하고, 배치 시간은 같은 trial 내에서 `batch_no`로 조인한다. 미반환 item ID는 `-1`이다. QPS와 지연은 top-100을 반환한 호출의 실측값이며, 100위 밖의 순위나 반환 깊이를 바꿨을 때의 성능을 확인하려면 새 검색이 필요하다.

## 확장 지표와 파라미터 스윕

같은 실행 디렉터리에서 MRR@k, nDCG@k, RBO, ε-근사 recall, Robustness-δ@K, 노출 분포, 꼬리 지연, 지연 한도 내 최대 QPS, 목표 recall에서의 QPS를 추가로 계산한다. CPU 실행 스크립트는 기본 깊이의 확장 지표도 함께 생성한다. 정의와 출처는 [확장 평가 지표](src/eval_metrics/README.md)에 정리한다.

```bash
python src/eval_metrics results/cpu-<run-id> --k 1 10 100
```

`efSearch`와 스레드 수를 바꾸는 측정은 [cpu-efsearch.json](configs/cpu-efsearch.json), [cpu-threads.json](configs/cpu-threads.json)을 `src/search.py`에 전달한다. [cpu-ivf.json](configs/cpu-ivf.json)은 CPU에서 FlatIP, HNSW와 함께 IVF-Flat, IVF-PQ를 `nprobe` 1~256으로 측정한다. IVF-PQ는 벡터를 13바이트로 압축하며, 각 크기의 `nlist`보다 큰 `nprobe`는 그 크기에서 측정하지 않는다. HNSW trial은 쿼리당 거리 계산 횟수와 그래프 이동 횟수를 `trial.json`의 `search_stats`에 기록한다.

데이터, 실행 로그, 결과 디렉터리는 저장소에서 제외한다. 실험 간 비교나 전달에는 실행별 ZIP을 사용한다.

## 논문 실험 재현

논문의 수치와 그림은 아래 실행에서 나온다. 모든 명령은 저장소 루트에서 `amazon-batch-search` 환경을 활성화한 상태로 실행한다. 먼저 `scripts/run_cpu.sh`를 한 번 실행해 데이터와 BPR 모델을 준비한다. 이후 실행은 같은 데이터와 모델을 재사용한다. `--plan`을 붙이면 실행할 조합과 측정 횟수만 출력한다.

| 실험 | 명령 | 출력 |
|---|---|---|
| CPU 기본 (FlatIP, HNSW)과 데이터·모델 준비. 두 서버 비교의 Intel 쪽 값 | `bash scripts/run_cpu.sh` | `results/cpu-<run-id>/` |
| CPU 네 방법 (FlatIP, HNSW, IVF-Flat, IVF-PQ), `nprobe` 1~256 | `bash scripts/run_config.sh configs/cpu-ivf.json` | `results/cpu-ivf-<time>/` |
| HNSW `efSearch` 100~3,200 | `bash scripts/run_config.sh configs/cpu-efsearch.json` | `results/cpu-efsearch-<time>/` |
| 검색 스레드 1~32 | `bash scripts/run_config.sh configs/cpu-threads.json` | `results/cpu-threads-<time>/` |
| MIPS→L2 변환 (HNSW-L2, IVF-Flat-L2)과 변환 전 방법 | `bash scripts/run_config.sh configs/cpu-l2.json` | `results/cpu-l2-<time>/` |
| GPU FlatIP, IVF-Flat, `nprobe` 1~256 | `bash scripts/run_config.sh configs/gpu-nprobe.json` | `results/gpu-nprobe-<time>/` |
| FlatIP의 batch 32 처리량 하락 (BLAS 임계값 1, 20, 33) | `bash scripts/run_flatip_blas.sh` | `results/flatip-blas-<host>-<time>/summary.csv` |
| HNSW와 IVF가 놓치는 아이템 | `bash scripts/run_miss_analysis.sh results/cpu-l2-<time>` | `results/miss-cause-cpu-l2-<time>/tables/` |
| 추천 품질 (held-out HR@10, NDCG@10) | `JOBS=8 bash scripts/run_rec_quality.sh` | `results/rec-quality/quality.csv` |

`run_config.sh`는 검색 뒤 `src/evaluate.py`와 `src/eval_metrics`(k = 1, 10, 100, 쿼리별 값 포함)를 실행한다. QPS와 지연은 기기와 부하에 따라 달라지므로, 속도 비교는 같은 실행 안의 값끼리 한다. Recall, 그래프 구조, IVF 리스트 순위는 같은 기기에서 다시 실행하면 같은 값이 나온다.

### MIPS→L2 변환

`HNSW-L2`와 `IVF-Flat-L2`는 같은 벡터의 내적 검색을 L2 검색으로 바꿔 수행한다 ([Bachrach et al., 2014](https://doi.org/10.1145/2645710.2645741)). 가장 큰 아이템 norm을 M이라 할 때 아이템 x에는 좌표 √(M² − ‖x‖²)를, 쿼리에는 0을 덧붙인다. 그러면 L2 거리가 가장 가까운 아이템이 내적이 가장 큰 아이템이 된다. 반환한 거리는 시간 측정 밖에서 내적 점수로 되돌리고, Recall은 다른 방법과 같은 exact 정답으로 계산한다. [변환 코드](src/worker.py)

### 분석

- **놓치는 아이템** ([analyze.py](analysis/miss_cause/analyze.py)): `cpu-l2` 실행의 저장된 결과에서 exact top-10의 (쿼리, 아이템) 쌍마다 각 방법이 찾았는지를 아이템 norm, 쿼리–아이템 코사인, 인기도 구간별로 집계한다. 실행과 같은 코드와 설정으로 인덱스를 다시 만들고, 저장된 검색 결과와 일치하는지 확인한 뒤 HNSW 맨 아래층의 들어오는 링크와 도달 가능한 아이템, IVF-Flat에서 정답 아이템의 리스트에 닿는 데 필요한 `nprobe`를 구한다. 모든 아이템을 방문하는 검색은 쿼리를 하나씩 처리하므로, 500K와 1M에서는 쿼리를 256개 대신 64개(변환 뒤 16개) 쓴다.
- **추천 품질** ([heldout.py](analysis/rec_quality/heldout.py)): 평가 사용자 20,000명마다 positive 하나를 떼어 낸 leave-one-out 분할에서 BPR을 [같은 설정](configs/train-full.json)으로 다시 학습한다. 떼어 낸 아이템은 가장 작은 후보 크기 안에서 고르므로 모든 크기에서 같은 사용자와 아이템을 쓴다. 학습에서 본 아이템을 뺀 결과의 처음 10개로 HR@10과 NDCG@10을 계산한다. 시간은 재지 않으므로 작업을 `JOBS`개씩 동시에 실행한다.

### 그림

그림 스크립트는 matplotlib을 쓰므로 matplotlib과 pandas가 있는 별도 Python 환경에서 실행한다(matplotlib 3.11.1, pandas 3.0.5, NumPy 2.4.6에서 확인). 각 스크립트는 PDF와 PNG를 함께 저장한다. 논문용 한 단 폭 그림에 `--bold`를 붙이면 축 이름을 굵게 그린다.

```bash
pip install matplotlib pandas   # 검색 환경과 다른 환경에서

# 논문용 한 단 폭 그림 (3.5 in)
python figures/plot_compact.py --base results/cpu-ivf-<time> --out results/figures
python analysis/miss_cause/plot_compact.py --tables results/miss-cause-cpu-l2-<time>/tables \
    --run results/cpu-l2-<time> --out results/figures
python figures/plot_speedup_l2.py --run results/cpu-l2-<time> --out results/figures

# 전체 폭 그림
python figures/plot_metrics.py --base results/cpu-ivf-<time> --efsearch results/cpu-efsearch-<time> \
    --threads results/cpu-threads-<time> --other <Intel 서버의 cpu-<run-id>> --out results/figures
python figures/plot_gpu.py --gpu results/gpu-nprobe-<time> --cpu results/cpu-l2-<time> --out results/figures
python figures/plot_blas_two_cpus.py --amd <AMD의 summary.csv> --intel <Intel의 summary.csv> --out results/figures
python analysis/miss_cause/plot.py --tables results/miss-cause-cpu-l2-<time>/tables \
    --run results/cpu-l2-<time> --out results/figures
python analysis/rec_quality/plot.py --table results/rec-quality/quality.csv --out results/figures
```

| 스크립트 | 그림 |
|---|---|
| `figures/plot_compact.py` | `fig1_qps_compact` (batch 크기별 QPS), `fig2_quality_compact` (후보 크기별 Recall@10, Robustness-0.9@10, 정답 0개 쿼리 비율, score loss@10) |
| `analysis/miss_cause/plot_compact.py` | `fig3_miss_compact` (norm, 코사인, 인기도 구간별로 놓친 비율), `fig4_mechanism_compact` (HNSW 도달 가능성, IVF 리스트 순위) |
| `figures/plot_speedup_l2.py` | `speedup_l2` (Recall@10 ≥ 0.9에서 exact 대비 속도, 변환 뒤). `--check`를 붙이면 값이 논문 표와 다를 때 멈춘다 |
| `figures/plot_metrics.py` | CPU 네 방법의 전체 폭 그림 12장 (처리량, 지연, 품질, 스윕, 스레드, 노출, 두 서버) |
| `figures/plot_gpu.py` | GPU와 CPU 비교 4장 |
| `figures/plot_blas_two_cpus.py` | 두 CPU의 BLAS 임계값별 FlatIP 처리량 |
| `analysis/miss_cause/plot.py` | 놓치는 아이템과 변환 전후 비교 6장 |
| `analysis/rec_quality/plot.py` | 추천 품질 3장 |

### 측정 기기

| 기기 | 사용한 실험 |
|---|---|
| AMD EPYC 9354 ×2 (64코어, SMT 끔), 메모리 377 GiB, NVIDIA H100 PCIe 80 GB | 위 표의 모든 실험 |
| Intel Xeon Gold 6338 ×2 (128스레드), 메모리 504 GiB | 두 서버 비교 (`run_cpu.sh`), BLAS 임계값 (`run_flatip_blas.sh`) |

두 기기 모두 같은 conda 환경을 쓰며, FAISS는 Intel MKL 2023.1에 링크된다.
