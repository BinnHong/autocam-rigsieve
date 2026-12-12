# 라이선스와 출처

[홈](README.ko.md) · [English](NOTICE.md) · [재현 방법](docs/reproduction.ko.md)

## 공유 범위

저장소에는 실험 코드, 문서, 집계 수치와 그 수치로 그린 그래프가 들어 있습니다. **AutoCam-RigSieve 자체 저작물에 별도의 오픈소스 라이선스를 부여하지 않았습니다.** 권리자의 허락이 필요한 재사용은 사전에 허가를 받으세요. `LICENSES/`의 라이선스는 해당 원저작물에 적용되며 그 조건은 계속 유효합니다.

외부 프로젝트의 전체 소스, 사전 학습 가중치, nuScenes 원자료, 장면 식별자, 보정값, 프레임별 예측, 선택 뷰 목록과 토큰 캐시는 제외했습니다. 로컬 실험 폴더를 저장소와 함께 배포하지 마세요.

## 수정한 코드

LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.

아래 파일에는 수정 사용 사실을 표시했습니다. 재배포 시 해당 저작권 고지, 수정 표시와 [Apache License 2.0 본문](LICENSES/Apache-2.0.txt)을 보존하세요. 연구에 사용한 버전의 [원본 라이선스](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/LICENSE), [고지와 면책 조건](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/NOTICE.md), [구성 요소별 목록](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/README.md)에서 근거를 확인할 수 있습니다.

| 저장소 구성 요소 | LoRD 원본 | 수정 내용 |
| --- | --- | --- |
| [`RigSievePlanner`](src/rigsieve.py) | [`encoder.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/planning/nav123d/lord_agents/encoder.py) | 풀링 전 뷰 토큰을 꺼내고 저장해 둔 특징을 입력으로 받을 수 있게 수정 |
| [`camera_ray_layout`](experiments/camera_removal/eval_nuscenes_yaw_sweep.py) | [`views.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/lord/views.py) | yaw 오차를 바꿔 가며 같은 가상 카메라 배치를 재사용 |
| [`render_selected`](experiments/view_selection/benchmark.py) | [`views.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/lord/views.py) | 선택한 타일만 재투영 |
| [`score_fixed`](experiments/restoration/run.py) | [`drivor.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/planning/nav123d/lord_agents/drivor.py) | 외부에서 지정한 후보 경로를 다시 채점 |

LoRD의 구성 요소 목록에는 포함된 DrivoR 디코더와 [DINOv2 소스](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/LICENSE)의 라이선스가 Apache-2.0으로 표시돼 있습니다. LoRD의 `lord/models/lss_bev.py`에 있는 NVIDIA Lift, Splat, Shoot 파생 구현은 [비상업 연구·평가에 한정하는 별도 조건](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/NVIDIA-LSS.txt)이 적용되어 이 저장소에서 제외했습니다. 외부 라이브러리는 각각의 라이선스를 따릅니다. 원저작물은 별도의 보증 없이 현 상태로 제공됩니다.

## 가중치와 데이터셋

| 별도로 준비하는 항목 | 확인할 조건 |
| --- | --- |
| [LoRD-S + DrivoR](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/drivor_lord_s.ckpt)와 [선택 사항인 단독 인코더](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/planning_lord_s_pretrain.ckpt) | [모델 카드](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/README.md)는 경로 계획용 가중치에 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)을 명시합니다. |
| Motional의 [nuScenes Mini](https://www.nuscenes.org/nuscenes) | [제공자 약관](https://nuscenes.org/terms-of-use)과 [LoRD 데이터 고지](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/README.md#f-datasets)에 CC BY-NC-SA 4.0 및 nuScenes 추가 조건이 명시돼 있습니다. |

CC BY-NC-SA 4.0 적용 자료는 출처, 라이선스 링크와 변경 사항을 표시하고 비상업적 목적으로 사용해야 합니다. 변형한 자료를 공유할 때는 동일조건변경허락 의무를 따르세요. 상업적 사용 전에는 최신 약관과 별도 권한을 확인해야 합니다. 이 코드를 공유받아도 외부 자료의 사용 권한이 자동으로 부여되지는 않습니다.

## nuScenes에서 파생된 결과

[nuScenes 데이터 약관](https://nuscenes.org/terms-of-use)은 표와 그래프를 포함한 파생 데이터에도 적용됩니다. 이 연구에서는 Motional의 [nuScenes Mini](https://www.nuscenes.org/nuscenes)에 기록된 자차 움직임과 예측 경로를 비교했습니다. 여러 프레임의 오차와 측정값을 집계해 표와 그래프로 정리했습니다. 원본 이미지와 실측 궤적은 저장소에 포함하지 않았습니다.

파생 데이터를 공유할 때는 nuScenes와 Motional을 출처로 밝히고 [데이터 약관](https://nuscenes.org/terms-of-use)과 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.ko) 링크를 제공하며 변경 사항을 표시하세요. 비영리 목적으로 사용하고 변형한 자료를 공유할 때는 동일한 라이선스를 유지하세요. 프로젝트 자체 저작물에 관한 권리 고지는 데이터 라이선스로 허용된 이용을 제한하지 않습니다.

제3자 자료에 예외 조건이 있는지 원본 메타데이터를 확인하세요. Motional이 연구에 참여했거나 연구를 보증하는 것처럼 표현하지 마세요. 그 밖의 이용에 관한 문의는 [nuScenes@motional.com](mailto:nuScenes@motional.com)으로 보내세요.

## 연구 출처

AutoCam-RigSieve는 독립적으로 진행한 실험입니다. 모델 및 데이터 제공자를 명시한 것은 출처를 밝히기 위함이며 해당 기관의 보증을 의미하지 않습니다.

- N. Sereyjol-Garros et al., [Lord of the Rigs: One Tokenizer to Drive Them All](https://arxiv.org/abs/2612.09726), 2026.
- Valeo.ai, [DrivoR](https://github.com/valeoai/DrivoR).
- H. Caesar et al., [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027), CVPR 2020.
