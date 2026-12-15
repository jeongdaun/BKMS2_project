# BKMS2_project · 배치 크기에 따른 추천 벡터 검색 성능

사용자 쿼리를 한 번에 몇 개씩 처리하느냐에 따라 벡터 검색의 처리량, 지연 시간, 재현율(Recall)이 어떻게 달라지는지 측정합니다. 임베딩은 Amazon Reviews 2023의 도서 평점으로 학습한 BPR 벡터입니다.

- **CPU**: FAISS의 정확 검색(FlatIP)과 근사 검색 HNSW, IVF-Flat, IVF-PQ를 비교합니다. HNSW와 IVF-Flat은 최대 내적 검색(MIPS)을 L2 거리 검색으로 바꾼 경우도 측정합니다.
- **GPU**: FlatIP와 IVF-Flat을 비교합니다.

모든 방법에 같은 후보 벡터와 사용자 쿼리를 넣고, 내적으로 구한 정확 검색 결과를 기준으로 Recall을 계산합니다.

## 설치

Linux x86-64에서 Conda, Bash, `curl`, `flock`, `sha256sum`이 필요합니다. 저장소 루트에서 잠금 파일에 맞춰 환경을 만듭니다.

```bash
bash scripts/recreate-env.sh amazon-batch-search
```

환경에는 Python 3.11, FAISS 1.9.0, implicit 0.7.2, NumPy 1.26.4가 들어 있습니다. GPU 실험에는 CUDA 12.1과 호환되는 NVIDIA 드라이버가 필요합니다. [environment.yml](environment.yml) · [Conda 잠금 파일](environment/conda-linux-64.lock) · [pip 잠금 파일](environment/pip-linux-64.lock)

FAISS 1.9.0은 glibc 2.32 이상이 필요합니다. Ubuntu 20.04처럼 glibc가 오래된 호스트에서는 [Ubuntu 24.04 컨테이너](environment/ubuntu2404-faiss.def) 안에서 같은 환경을 실행하세요. GPU를 쓸 때는 `apptainer exec`에 `--nv`를 추가합니다.

```bash
apptainer build ubuntu2404-faiss.sif environment/ubuntu2404-faiss.def
conda activate amazon-batch-search
apptainer exec --cleanenv ubuntu2404-faiss.sif env PATH="$CONDA_PREFIX/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 \
    bash scripts/run_cpu.sh --plan
```

## 빠른 시작

아래 명령은 모두 저장소 루트에서 환경을 활성화한 뒤 실행합니다. `--plan`은 실행할 조건과 측정 횟수만 출력합니다.

```bash
conda activate amazon-batch-search
bash scripts/run_cpu.sh --plan
bash scripts/run_cpu.sh
```

처음 실행하면 Books 원본을 내려받아 SHA-256을 확인한 뒤 전처리, BPR 학습, 정답 계산, 검색 측정을 차례로 진행합니다. 다음 실행부터는 준비된 데이터와 모델을 재사용합니다. 결과는 `results/cpu-<run-id>/`에, 로그는 `logs/`에 저장됩니다. 함께 만들어지는 `results/cpu-<run-id>.zip`에는 원시 결과와 재평가 코드가 들어 있습니다.

## 실험 설정

| 설정 | 기본값 |
| --- | --- |
| 후보 아이템 수 | 1만, 5만, 10만, 50만, 100만 |
| 배치 크기 | 1, 8, 32, 128, 512 |
| CPU 스레드 수 | 검색 8개, 인덱스 구축 1개 |
| HNSW | `M=32`, `efConstruction=200`, `efSearch=200` |
| IVF-Flat, IVF-PQ | `nlist=round(√N)`, IVF-PQ는 벡터당 13바이트 |
| 반복 | 조건별 3회, 반복당 쿼리 1,024개, 워밍업 3배치 |
| 저장 범위와 품질 지표 | 쿼리별 상위 100개, Recall@10·Recall@20 |

기본 실험(`run_cpu.sh`)은 후보 규모 5가지, 배치 크기 5가지, 방법 2가지(FlatIP, HNSW)를 조합한 50개 조건을 3회씩, 총 150회 측정합니다. 인덱스는 규모와 방법마다 한 번 구축하고, 배치와 반복의 실행 순서는 고정 시드로 섞습니다. [CPU 설정](configs/cpu.json)

## 데이터와 임베딩

- **데이터**: Amazon Reviews 2023 Books 평점 파일(`0-core rating-only` CSV)에서 4점 이상을 긍정 평가로 봅니다. 긍정 평가한 사용자가 많은 도서 100만 권을 고르며, 최종 데이터는 사용자 약 810만 명과 긍정 평가 약 2,005만 건입니다. [데이터 설정과 SHA-256](configs/dataset.json) · [원본 CSV](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/benchmark/0core/rating_only/Books.csv)
- **임베딩**: `implicit`의 CPU BPR로 잠재 요인 64개, 20에포크 학습합니다. 아이템 편향을 포함한 65차원 `float32` 벡터를 정규화 없이 내적으로 비교합니다. [BPR 설정](configs/train-full.json)
- **인덱스와 쿼리**: 후보가 N개이면 아이템 행렬의 앞 N행으로 인덱스를 만듭니다. 쿼리는 학습 데이터에서 두 권 이상 긍정 평가한 사용자 중에서 뽑습니다.

## 측정 방식

- **QPS**는 전체 쿼리 수를 배치 검색 시간의 합으로 나눈 값입니다. 쿼리 준비, 워밍업, 파일 저장은 측정에서 뺍니다. GPU 검색 시간에는 호스트–GPU 전송과 CUDA 동기화가 포함됩니다.
- **Recall@k**는 정확 검색 상위 k개 중 검색 결과 상위 k개에 들어간 비율입니다. 정답은 CPU에서 `float32` FlatIP로 구하며, CPU와 GPU가 같은 정답을 씁니다.
- **구축 시간과 메모리**는 검색과 따로 잽니다. CPU는 프로세스 RSS를, GPU는 NVML로 읽은 프로세스 메모리를 기록합니다.

## 논문 실험 재현

먼저 `bash scripts/run_cpu.sh`로 데이터와 모델을 준비한 뒤 아래 명령을 실행합니다. CPU 기본 실험 없이 데이터와 모델만 준비하려면 `bash scripts/download.sh`, `python src/prepare.py`, `python src/train.py configs/train-full.json`을 차례로 실행하세요.

| 실험 | 명령 |
| --- | --- |
| CPU 기본 실험(FlatIP, HNSW) | `bash scripts/run_cpu.sh` |
| CPU 4종 비교, `nprobe` 1–256 | `bash scripts/run_config.sh configs/cpu-ivf.json` |
| HNSW `efSearch` 100–3,200 | `bash scripts/run_config.sh configs/cpu-efsearch.json` |
| 검색 스레드 1–32개 | `bash scripts/run_config.sh configs/cpu-threads.json` |
| MIPS→L2 변환(HNSW-L2, IVF-Flat-L2) | `bash scripts/run_config.sh configs/cpu-l2.json` |
| GPU FlatIP, IVF-Flat, `nprobe` 1–256 | `bash scripts/run_config.sh configs/gpu-nprobe.json` |
| 배치 32에서 FlatIP 처리량이 떨어지는 원인(BLAS 임계값 1, 20, 33) | `bash scripts/run_flatip_blas.sh` |
| HNSW와 IVF가 놓친 아이템 | `bash scripts/run_miss_analysis.sh results/cpu-l2-<time>` |
| 추천 품질(HR@10, NDCG@10) | `JOBS=8 bash scripts/run_rec_quality.sh` |

결과는 모두 `results/` 아래에 실험 이름과 실행 시각으로 저장됩니다. `run_config.sh`는 검색을 마친 뒤 Recall, QPS, 확장 지표까지 계산합니다. QPS와 지연 시간은 장비와 부하에 따라 달라지므로 같은 실행에서 잰 값끼리 비교하세요. Recall은 같은 장비에서 다시 실행하면 그대로 재현됩니다. 그림 스크립트는 `figures/`와 `analysis/` 아래에 있습니다.

### MIPS→L2 변환

`HNSW-L2`와 `IVF-Flat-L2`는 최대 내적 검색을 L2 거리 검색으로 바꿔 수행합니다. 아이템 벡터 노름의 최댓값을 $M$이라 할 때, 아이템 벡터 $x$ 끝에 $\sqrt{M^2 - \lVert x \rVert_2^2}$를, 쿼리 끝에 0을 붙입니다. 그러면 L2 거리가 가까운 순서가 내적이 큰 순서와 같아집니다. 반환된 거리는 시간 측정이 끝난 뒤 내적 점수로 되돌립니다. [Bachrach et al. (2014)](https://doi.org/10.1145/2645710.2645741) · [변환 코드](src/worker.py)

### 분석

- **놓친 아이템**: `cpu-l2` 결과에서 정확 검색 상위 10개의 각 쿼리–아이템 쌍을 어느 방법이 찾았는지 아이템 노름, 코사인 유사도, 인기도 구간별로 집계합니다. 같은 설정으로 인덱스를 다시 만들어 저장된 결과와 일치하는지 확인한 뒤, HNSW 그래프에서 도달할 수 있는 아이템과 IVF-Flat에서 정답에 닿는 데 필요한 `nprobe`를 구합니다. [코드](analysis/miss_cause/analyze.py)
- **추천 품질**: 평가 사용자 2만 명마다 긍정 평가한 도서 한 권을 떼어 두고(leave-one-out) 나머지로 BPR을 다시 학습합니다. 이미 평가한 도서를 뺀 검색 결과 상위 10개로 HR@10과 NDCG@10을 계산합니다. [코드](analysis/rec_quality/heldout.py)

### 측정 기기

| 장비 | 실행한 실험 |
| --- | --- |
| AMD EPYC 9354 ×2(64코어), 메모리 377 GiB, NVIDIA H100 PCIe 80 GB | 위 표의 모든 실험 |
| Intel Xeon Gold 6338 ×2(128스레드), 메모리 504 GiB | 두 서버 비교(`run_cpu.sh`), BLAS 임계값(`run_flatip_blas.sh`) |

두 서버 모두 같은 Conda 환경에서 Intel MKL 2023.1과 연동된 FAISS를 사용했습니다.

## 결과 파일

경로는 각 실행의 결과 디렉터리를 기준으로 합니다.

| 경로 | 내용 |
| --- | --- |
| `metrics/k-10-20/summary.csv` | 조건별 QPS, 지연 시간, Recall, 구축 시간과 메모리 |
| `metrics/k-10-20/by_repeat.csv` | 반복별 지표와 원시 파일 경로 |
| `metrics/extended/` | NDCG, MRR, RBO, 쿼리별 Recall 분포, 노출 분포, 꼬리 지연 시간 등 확장 지표 |
| `items-N/truth/topk.parquet` | 쿼리별 정확 검색 상위 100개 |
| `items-N/METHOD/batch-BBBB/repeat-RR/` | 검색 결과(`hits.parquet`), 배치별 시간(`latencies.parquet`), 설정(`trial.json`) |
| `run.json`, `hardware.json` 등 | 실행 설정, 데이터·모델 버전, 하드웨어 정보 |

`efSearch`, `nprobe`, 스레드 수를 바꾼 실험은 배치와 반복 디렉터리 사이에 파라미터 디렉터리가 하나 더 있습니다. 저장된 결과로 다른 k(1–100)의 지표를 다시 계산하려면 `python src/eval_metrics results/<run> --k 1 10 100`을 실행하세요. CPU 실행 ZIP은 그 안의 `evaluation/README.md`를 따라 ZIP만으로 다시 평가할 수 있습니다. [확장 지표 정의](src/eval_metrics/README.md)

데이터, 로그, 결과 디렉터리는 저장소에 포함하지 않습니다.
