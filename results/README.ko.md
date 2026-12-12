# 집계 데이터

[English](README.md) · [결과 해석](../docs/results.ko.md) · [재현 방법](../docs/reproduction.ko.md)

경로 지표는 Motional의 [nuScenes Mini](https://www.nuscenes.org/nuscenes)로 계산했습니다. 데이터에서 파생된 표와 그래프에는 [nuScenes 데이터 약관](https://nuscenes.org/terms-of-use)과 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.ko)이 적용됩니다. [출처 표기와 재사용 조건](../NOTICE.ko.md#nuscenes에서-파생된-결과)을 확인하세요.

`dev`는 개발 장면 6개, `holdout`은 원래 고정 뷰 목록 평가용으로 남겨 둔 장면 4개입니다. 참조 실험 전에 두 표본의 결과를 모두 확인한 상태였습니다. 거리는 m 단위입니다. 여러 실험 조건이 같은 프레임을 공유할 수 있습니다.

| 파일 | 읽는 방법 |
| --- | --- |
| [view_selection.json](view_selection.json) | 개발 단계의 뷰 수 검토, 36뷰 선택법 비교, ΔFDE 민감도와 CPU 실측값입니다. `original`은 최초 10프레임, `paired`는 오차 평가와 같은 40프레임에서 재측정한 결과입니다. |
| [metrics.csv](metrics.csv) | 보고서와 그림에 쓰인 반올림 수치입니다. `id`는 고유하며 `n`은 `count_unit` 단위로 센 표본 수입니다. `timed`는 `holdout` 중 시간을 측정한 10프레임입니다. |
| [switches.csv](switches.csv) | 고정 36뷰에서 DrivoR의 선택 후보가 바뀐 횟수입니다. 끝 네 열은 후보와 채점용 토큰을 각각 교체했을 때 36뷰의 선택 번호가 재현됐는지 구분합니다. `restore` 실행 시 `runs/restoration/planner_analysis/`에 생성됩니다. |
| [policies.csv](policies.csv) | 표본과 정책별로 한 행입니다. `fixed30/36/47`은 고정 뷰 수, `endpoint`는 끝점 안정 규칙, `probe`는 다른 장면 참조 방식입니다. `mean_calls`는 평균 경로 계획기 호출 수입니다. |
| [decision.json](decision.json) | 참조 실험의 기준과 판정, 평균 뷰 수를 맞춰 고정 방법을 섞은 비교군의 기댓값입니다. `adjacent`는 30·36뷰, `random_30_47`은 30·47뷰를 혼합합니다. |
| [rankings.csv](rankings.csv) | 표본, 뷰 순서, 뷰 수(`k`), 사건, 순위 지표별 한 행입니다. `positives`는 사건 수, `positive_scenes`는 사건이 발생한 장면 수입니다. 한 종류만 관측돼 비교가 불가능하면 `NA`로 표시합니다. |
| [uncertainty.csv](uncertainty.csv) | 장면 단위로 4,000번 재표집한 95% 백분위 구간입니다. `valid`는 유효 반복 수입니다. `difference_vs_best`는 반복마다 가장 높은 비교 방법의 AUROC를 뺀 값입니다. |
| [mechanism.csv](mechanism.csv) | 30뷰에서 `slot_changes`는 전체 결과와 1위 후보 번호가 다른 프레임 수, `no_near`는 전체 경로와 가까운 후보가 없는 프레임 수입니다. `any_trigger`와 `all_trigger`는 개별 참조 입력 중 하나 이상 또는 모두가 경고를 낸 프레임 수입니다. |

ΔFDE의 기준은 47뷰이며, 카메라 실험에서는 오류 카메라를 유지한 결과를 기준으로 합니다. `severe_count`는 오차가 1 m 넘게 늘어난 수, `large_endpoint_count`는 예측 끝점끼리 1 m 넘게 떨어진 수입니다. `false_stops`는 [경로 또는 오차 허용치](../experiments/omission/protocol.ko.md)를 하나라도 넘긴 조기 종료 수입니다.

[view_selection.json](view_selection.json)의 `mean_relative_l2`는 47뷰 전체 대비 풀링 토큰의 상대 L2 오차입니다. `reduction_pct`는 방식별 전체 측정 시간의 중앙값을 비교합니다. `median_frame_reduction_pct`는 프레임마다 두 방식의 3회 측정 중앙값으로 단축률을 계산한 뒤 그 중앙값을 구합니다. 반복 횟수와 난수 시드는 프레임 수에 더하지 않습니다. 실행 환경의 `null` 값은 기록이 없다는 뜻입니다.

저장소 루트에서 아래 명령을 실행하면 Python 표준 라이브러리만으로 수치의 일관성을 검사할 수 있습니다. 로컬 실험 출력으로 다시 집계하는 방법은 [고정 뷰 목록의 시간 측정](../docs/reproduction.ko.md#고정-뷰-목록의-시간-측정)을 참고하세요.

```bash
python -m unittest discover -s tests -p "test_results*.py"
```
