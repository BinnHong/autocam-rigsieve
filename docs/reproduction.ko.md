# CPU 실험 재현 방법

[홈](../README.ko.md) · [English](reproduction.md) · [실험 결과](results.ko.md) · [라이선스](../NOTICE.ko.md)

확인하려는 내용에 맞춰 필요한 실험만 실행할 수 있습니다. Git으로 복제한 저장소 루트에서 명령을 실행합니다. 추론 환경은 Linux, Bash, Python 3.10 기준입니다. 학습이나 GPU는 필요하지 않습니다.

| 작업 | 준비물 |
| --- | --- |
| 공개 집계값 검증 | Python 3.10 이상 표준 라이브러리 |
| 그림 다시 만들기 | Python과 Matplotlib |
| 전체 단위 테스트 | NumPy, SciPy, scikit-learn과 CPU용 PyTorch |
| 합성 입력 추론 | 전체 Python 환경, LoRD와 DINOv2 소스, 경로 계획 체크포인트 |
| 전체 실험 재현 | 위 항목과 nuScenes Mini |

## 모델 파일 없이 결과 확인하기

```bash
python -m unittest discover -s tests -p "test_results*.py"
```

[공개한 집계값](../results/README.ko.md)의 일관성을 확인하고 합성 입력으로 [집계 코드](../scripts/summarize_views.py)를 검사합니다. 개별 예측을 검증하려면 원본 영상과 가중치가 필요합니다.

```bash
python -m pip install matplotlib
python scripts/plot_results.py --language ko
```

기본값으로 `runs/figures/`에 처리 흐름도와 결과 그래프 3개를 저장합니다. 한국어는 Noto Sans CJK KR 등 한글 글꼴이 필요합니다. 영어만 만들려면 언어 옵션을 생략하고, 두 언어 모두 만들려면 `--language both`를 사용합니다. 저장소에 포함된 그래프를 다시 만들려면 `--output docs/figures`를 추가합니다. 글꼴과 Matplotlib 버전에 따라 모양이 조금 달라질 수 있습니다.

## 환경 설정과 테스트

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt
source scripts/env.sh
python -m unittest discover -s tests -v
```

[환경 설정 스크립트](../scripts/env.sh)는 모듈 검색 경로, Torch Hub 폴더와 OpenMP 스레드 수 4개를 지정합니다. 새 셸에서는 가상환경을 활성화한 뒤 스크립트를 다시 불러오세요. 단위 테스트는 외부 모델 소스, 가중치, 장면 파일 없이 실행할 수 있습니다.

## 합성 입력 추론

외부 파일을 받기 전에 [구성 요소별 이용 조건](../NOTICE.ko.md)을 확인하세요. 아래 버전으로 두 소스를 고정합니다. 실험에서는 LoRD의 Git 커밋을 기록합니다. DINOv2는 아래 로컬 폴더에서만 불러오며, 소스가 없으면 중단합니다.

```bash
git clone https://github.com/valeoai/lord.git external/lord
git -C external/lord checkout --detach a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56

dino=7764ea0f912e53c92e82eb78a2a1631e92725fc8
hub="$TORCH_HOME/hub/facebookresearch_dinov2_$dino"
git clone https://github.com/facebookresearch/dinov2.git "$hub"
git -C "$hub" checkout --detach "$dino"
```

[모델 제공처](https://huggingface.co/nsereyjol/lord)에서 **경로 계획용** [`drivor_lord_s.ckpt`](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/drivor_lord_s.ckpt)를 받아 다음 위치에 저장합니다.

```text
runs/planning/ke/drivor_lord_s/released/lightning_logs/version_0/checkpoints/last.ckpt
```

불러오기 전 SHA-256 `ec5152b131120e8c044e6721a11ecc70e9daeeb56f7d6033bd94d70faebe999f`와 일치하는지 검사합니다. 이 파일에는 인코더와 경로 계획기 가중치가 함께 들어 있습니다.

```bash
python experiments/camera_removal/smoke_rigsieve.py
```

학습 가능한 파라미터 수가 0이고 합성 카메라 두 대에서 총 5뷰가 나와야 합니다. 두 대 모두 사용한 경우와 한 대씩 제외한 경우에 대해 직접 추론과 캐시 추론을 비교합니다. 출력된 폴더의 `results.json`에서 결과를 확인할 수 있습니다.

### 인코더만 확인하기 (선택 사항)

전체 실험에는 위 결합 체크포인트 하나만 필요합니다. 두 소스를 준비한 뒤 `python experiments/camera_removal/smoke_lord.py --random-init`을 실행하면 가중치 없이도 인코더의 출력 크기를 확인할 수 있습니다. 단독 인코더의 사전 학습 가중치를 사용하려면 `--checkpoint /path/to/planning_lord_s_pretrain.ckpt`를 지정합니다. 로더는 [제공자가 공개한 SHA-256](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/planning_lord_s_pretrain.ckpt)을 확인한 뒤에만 Lightning 학습 설정을 읽습니다. 두 테스트 모두 기본값은 CPU입니다.

## nuScenes Mini

제공자 약관에 따라 [v1.0-mini](https://www.nuscenes.org/nuscenes)를 준비합니다. 메타데이터를 `data/nuscenes-mini/v1.0-mini/`에, 이미지를 `data/nuscenes-mini/samples/`에 놓습니다. 한 프레임의 정상·오염·오류 카메라 제거 조건을 비교하려면 다음 명령을 사용합니다.

```bash
python experiments/camera_removal/eval_nuscenes_oracle.py \
  --data data/nuscenes-mini --camera CAM_FRONT --yaw-deg 5 --samples 1
```

### 전체 실험

기존 실험 출력이 없는 상태에서 시작하세요. [실행 스크립트](../scripts/reproduce.sh)는 중간 산출물을 `runs/`에 저장합니다. 전체 yaw 실험과 직접 시간 측정은 실제 이미지를 인코딩하므로 CPU에서 수 시간이 걸릴 수 있습니다. 100프레임의 뷰별 토큰 캐시만으로도 디스크 공간이 약 1.8 GiB 필요합니다. 각 명령이 앞선 결과를 읽으므로 순서대로 실행합니다.

```bash
bash scripts/reproduce.sh sweep
bash scripts/reproduce.sh select
bash scripts/reproduce.sh paired
bash scripts/reproduce.sh restore
bash scripts/reproduce.sh prefixes
bash scripts/reproduce.sh reference
```

| 명령 | 확인할 출력 |
| --- | --- |
| `sweep` | +5° 기준 실행 2개와 `runs/yaw_sweep/`의 100프레임 × 4대 × 10개 각도 결과 |
| `select` | `runs/view_selection/`의 뷰별 캐시, 고정 목록, 같은 평가 프레임의 오차와 시간 |
| `paired` | 평가용 40프레임 전체의 후속 측정과 `runs/paired/view_selection.json` 집계 파일 (선택 사항) |
| `restore` | `runs/restoration/`의 최대 악화 프레임 재현, 단일·쌍 복원, 교환과 교차 채점 |
| `prefixes` | `runs/early_exit/`의 `prefix_records.csv`, `policy_exit_metrics.csv`와 `decision.json` |
| `reference` | `runs/omission/summary/`의 정책 지표, 순위 성능과 `decision.json` |

별도의 카메라 제거·영상 가림 비교를 재현하려면 `sweep` 이후 `bash scripts/reproduce.sh cameras`를 실행합니다. 결과는 `runs/importance/`에 저장됩니다. 뷰 선택 실험과는 독립적으로 실행됩니다.

### 고정 뷰 목록의 시간 측정

`select` 이후 `paired`를 실행하면 평가 표본 전체에서 처리 시간을 다시 측정합니다. 원본 영상과 앞서 고정한 뷰 목록이 필요합니다. [벤치마크](../experiments/view_selection/benchmark.py)는 기존 10프레임 측정값을 보존하고 새 디렉터리에 결과를 기록합니다. 직접 추론 결과를 매번 토큰 캐시와 대조하며 불일치하면 중단합니다. 이후 복원 실험은 이 측정을 건너뛰어도 실행할 수 있습니다.

추론을 마친 결과만으로 집계값을 다시 계산하려면 새 출력 파일을 지정합니다.

```bash
python scripts/summarize_views.py --paired runs/paired --output runs/comparison.json
```

최초 측정만 집계하려면 `--paired runs/paired`를 생략하세요. 두 방식의 프레임 쌍, 준비 실행, 반복 횟수, 처리한 뷰 수와 기존 프레임별 오차의 일치 여부를 검사합니다. [공개 집계값](../results/view_selection.json)과 대조할 수 있습니다. 원본 CSV와 실행 환경 기록에는 표본 식별자가 들어 있으므로 로컬에 보관하세요.

### 실행 결과 대조

스크립트는 체크포인트, 장면 분할, 고정 뷰 목록과 캐시의 일치 여부를 검사합니다. 실행 중 입력을 바꾸지 마세요. 참조 실험에서는 [실험 설계](../experiments/omission/protocol.ko.md)의 영문 원본과 누적 뷰 입력 파일의 해시를 예측 전과 저장 전에 대조하고, 채점 전에 판단표도 확인합니다. 해시가 다르면 해당 실행과 일치하는 버전을 사용하거나 새 출력 폴더에 `reference`를 다시 실행하세요. 집계값은 [실험 결과](results.ko.md)와 대조하고, 시간 비교 시 CPU, 스레드 수와 라이브러리 버전을 기록하세요. 기존 실험은 추론과 통계 분석에 별도의 Python 환경을 사용했으며 위 설치 목록은 두 환경을 통합했습니다. 환경에 따라 부동소수점 계산과 시간에 차이가 생길 수 있습니다.

`data/`, `external/`, `.cache/`, `runs/`는 로컬에 보관하세요. 실행 결과 요약 폴더에도 장면별 파일이 포함됩니다. [results/](../results/README.ko.md)에는 공유할 집계 자료만 선별했습니다.
