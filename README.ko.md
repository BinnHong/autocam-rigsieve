# AutoCam-RigSieve

[English](README.md) · **한국어**　|　[실험 결과](docs/results.ko.md) · [재현 방법](docs/reproduction.ko.md) · [라이선스](NOTICE.ko.md)

자율주행 경로 계획기가 더 적은 뷰를 처리해도 같은 경로를 고를 수 있을까요? AutoCam-RigSieve는 [LoRD-S](https://github.com/valeoai/lord) 인코더와 [DrivoR](https://github.com/valeoai/DrivoR) 경로 계획기의 가중치를 고정하고 nuScenes Mini 10개 장면의 100프레임으로 이 질문을 검토했습니다. CPU에서 직접 추론하거나 저장한 토큰을 재사용해 경로가 달라진 원인을 추적할 수 있습니다.

**탐색 연구를 마쳤습니다.** 물리 카메라 4대를 모두 유지하고 보정 구성별로 고정한 목록에 따라 가상 뷰 47개 중 36개만 투영했습니다. 같은 평가용 40프레임에서 다시 측정한 CPU 지연시간 중앙값은 **26.3% 감소**했습니다. 4초 뒤 위치 오차(FDE)는 평균 0.088 m 줄었지만, 가장 많이 악화된 프레임에서는 **4.915 m 증가**했습니다.

![CPU 지연시간과 특정 프레임을 제외했을 때의 평균 FDE 변화](docs/figures/latency.ko.png)

가장 크게 개선된 한 프레임을 제외하면 평균 변화가 **+0.057 m**로 뒤집힙니다. 정확도가 일관되게 향상된다는 근거는 부족합니다. 시험한 적응형 규칙 중 개발·평가 표본 모두에서 처리 뷰 수와 오차 기준을 만족한 방법은 없었습니다. [최초 10프레임과 전체 40프레임의 측정 결과 및 실패 사례](docs/results.ko.md)를 함께 확인할 수 있습니다.

## 작동 방식

![실측 경로는 선택한 뷰를 투영하고 경로 후보 64개를 채점한다. 오프라인 분석은 최대 풀링 전의 토큰을 재사용한다.](docs/figures/pipeline.ko.png)

실측에서는 영상 투영과 인코딩 전에 처리할 뷰를 선택합니다. 오프라인 분석에서는 뷰별 256 × 384 토큰 배열을 저장합니다. 뷰 조합을 바꿔 원소별 최댓값을 다시 구하면 인코더를 재실행하지 않고도 어떤 뷰를 생략했을 때 선택 경로가 바뀌는지 확인할 수 있습니다.

| 연구 질문 | 코드 |
| --- | --- |
| 보정이 틀어진 카메라를 제외하면 오차가 줄어드는가? | [카메라 제거](experiments/camera_removal/) |
| 인코딩 전에 어떤 뷰를 생략할 수 있는가? | [고정 뷰 선택](experiments/view_selection/) |
| 계획기가 다른 경로를 선택한 이유는 무엇인가? | [뷰 복원과 후보 재채점](experiments/restoration/) |
| 뷰를 언제까지 추가해야 하는지 알 수 있는가? | [조기 종료](experiments/early_exit/) · [다른 장면 참조](experiments/omission/protocol.ko.md) |

## 가중치와 데이터 없이 확인하기

저장소 루트에서 Python 3.10 이상으로 [집계 결과](results/README.ko.md)의 일관성을 검사합니다. 별도 패키지는 필요 없습니다.

```bash
python -m unittest discover -s tests -p "test_results*.py"
```

`runs/figures/`에 그림 4개를 다시 만들려면 Matplotlib을 설치하고 아래 명령을 실행하세요. 한국어 그림에는 Noto Sans CJK KR 등 한글 글꼴이 필요합니다.

```bash
python -m pip install matplotlib
python scripts/plot_results.py --language ko
```

전체 테스트, 합성 입력 추론, 데이터 배치와 같은 프레임을 사용한 CPU 시간 측정 절차는 [재현 방법](docs/reproduction.ko.md)에 정리했습니다.

## 연구 범위와 기여

기록된 자차 궤적과 예측 경로를 비교한 소규모 오프라인 실험입니다. 폐루프 주행 성능이나 안전성은 검증하지 않았습니다. 후속 검증에는 독립적인 장면이 필요합니다. 추가 학습은 하지 않았습니다.

프로젝트 소유자가 연구 질문과 제약 조건을 정했습니다. OpenAI Codex가 실험 설계, 구현, 실행, 분석 및 문서 작성을 지원했습니다. 모델과 데이터의 출처는 [원 프로젝트 목록](NOTICE.ko.md)에 명시했습니다.

가중치와 데이터는 비상업적 이용 조건에 따라 별도로 받으세요. nuScenes Mini에서 파생된 표와 그래프에는 [nuScenes 데이터 약관](https://nuscenes.org/terms-of-use)과 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.ko)이 적용됩니다. **이 프로젝트의 독자적인 저작물에는 포괄적인 오픈 소스 라이선스를 부여하지 않았습니다.** 재사용 전 [구성 요소별 이용 조건과 출처](NOTICE.ko.md)를 확인하세요.
