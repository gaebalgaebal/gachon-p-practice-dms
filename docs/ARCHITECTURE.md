# 실제 아키텍처와 판정 방식

## 실행 경로

```mermaid
flowchart TD
    I[OpenCV 웹캠 또는 영상 입력] --> R[해상도 조정 및 주 운전자 ROI]
    R --> M[MediaPipe Face Landmarker]
    M --> E[좌우 EAR·MAR 및 얼굴 변환 행렬]
    E --> C[정면 및 눈 뜬 상태 보정]
    C --> T[연속시간 규칙 및 누락 처리]
    R --> A[선택적 학습된 MobileNetV3-Small]
    T --> O[졸음 및 얼굴 방향 상태]
    A --> O
    O --> U[OpenCV 상태 화면 및 경고]
    O --> L[프레임 및 이벤트 JSONL]
```

## 모듈

| 모듈 | 역할 |
| --- | --- |
| dms.vision | 실제 MediaPipe VIDEO 모드 추론, Observation 생성 |
| dms.calibration | 중립 얼굴 방향·눈 뜬 EAR 보정, 시간 가중 감김 비율 |
| dms.state | 타임스탬프·히스테리시스·연속시간 판정 |
| dms.live | 입력·ROI·화면·이벤트·기록·실행 통계 통합 |
| dms.action | 선택적 과제 학습 체크포인트 로딩·추론 |
| dms.metrics | unknown을 누락시키지 않는 분류 평가 |
| dms.__main__ | 기존 합성 특징 CSV 재생 경로 |
| dms.product | CLI·UI 공통 프레임 추론 엔진과 제품 상태 계약 |
| dms.services | 카메라, 설정, 세션, 진단, 모델 무결성 서비스 |
| dms.desktop | Windows 데스크톱 화면과 백그라운드 추론 스레드 |

## 제품 실행 계층

데스크톱 UI와 기존 CLI는 동일한 `DmsEngine`을 사용한다. UI 스레드는 화면 갱신과 사용자 입력만 처리하고, 카메라 읽기와 추론은 별도 작업 스레드에서 실행한다. 제품 세션은 개별 프레임을 저장하지 않고 경고 이벤트와 성능 요약만 기록한다.

`CameraService → DmsEngine → SessionService` 흐름을 기준으로 UI를 교체하거나 기업 측 연동 계층을 추가할 수 있다. 휴대폰 행동 결과는 시험 설정을 명시적으로 켠 경우에만 엔진에 로드되며 운영 경고 판정에는 포함하지 않는다.

## 얼굴 특징

- **EAR**: 6개 눈 포인트의 두 수직 거리 합 / 수평 거리의 두 배. 정규화 좌표를 픽셀로 변환해 화면 종횡비 왜곡을 줄입니다. 좌우 눈 EAR 평균을 사용합니다.
- **MAR**: 입 양끝 너비에 대한 세 쌍의 입술 수직 거리 평균 비율입니다. 진입·복귀 임계값과 지속시간을 적용해 짧은 말하기 동작과 하품 후보를 구분합니다. 임계값은 YawDD 검증 전 초기 설정입니다.
- **Head Pose**: MediaPipe의 canonical-face-to-detected-face 변환 행렬에서 SVD로 회전 성분을 정리하고 ZYX Euler 각도(yaw/pitch/roll)를 구합니다. 카메라 정면 대비 값은 보정 중앙값과의 차이입니다. 별도 solvePnP/실제 시선 벡터 모델은 사용하지 않습니다.
- **실제 시선 벡터**: OpenVINO `gaze-estimation-adas-0002`가 좌·우 눈 crop과 Head Pose를 입력받아 3차원 gaze vector를 출력합니다. 이를 카메라 기준 yaw/pitch 각도로 변환해 전방 미주시 판정에 사용합니다. 모델 출력이 없거나 무효이면 홍채 프록시로 대체하지 않고 판단을 보류합니다.
- **홍채 상대 위치**: MediaPipe 홍채 중심 비율은 보정 안정성과 진단 정보로만 유지합니다. gaze 모델이 활성화된 운영 경로의 상태 판정에는 사용하지 않습니다.

MediaPipe는 num_faces=2로 모호한 다인 입력을 감지합니다. 이 설정에서 MediaPipe 자체 단일 얼굴 smoothing은 적용되지 않으므로 후단 시간 규칙을 사용합니다. 추적 신뢰도 설정은 검출기 내부 기준이며 프레임별 calibrated confidence를 출력한다고 주장하지 않습니다.

## 보정과 시간 규칙

1. 유효한 단일 얼굴로 최소 15개 표본·2초 이상 보정. 눈 뜬 EAR 및 yaw/pitch 중앙값을 저장합니다. 보정 전 상태는 unknown입니다.
2. 보정 창의 yaw/pitch 표준편차 < 5°, EAR 표준편차 < 0.04일 때 안정된 기준으로 받습니다. 정면·눈 뜬 상태 여부는 사용자 시연 절차의 가정입니다.
3. 눈 감김 시작 임계값 = 보정 EAR × 0.65, 회복 = × 0.80. 연속 감김 1.5초에 suspected. 이 비율은 검증 전 초기 설정입니다.
4. |보정 yaw| > 25°, |보정 pitch| > 20°, |홍채 수평 편차| > 0.12 또는 |수직 편차| > 0.18 중 하나가 1.5초 지속되면 off_forward. 짧은 이탈 대기는 unknown, 정면 복귀는 forward입니다. 홍채 임계값은 데이터 검증 전 초기값입니다.
5. 얼굴 유실·여러 얼굴·너무 작은 얼굴·과도한 자세는 판단 불가. 기존 경고를 현재 상태로 유지하지 않으며 누적 이력을 초기화합니다.
6. 타임스탬프 간격 > 0.75초면 연속시간 이력을 초기화합니다. 파일은 영상 시간, 카메라는 monotonic capture 시간을 사용합니다. MediaPipe 호출 시 ms는 엄격하게 증가시킵니다.
7. 최근 30초의 관측된 구간에 대해 시간 가중 눈 감김 비율과 관측 coverage를 함께 출력합니다. 누락 시 이력은 초기화합니다. 임상적 PERCLOS나 졸음 3상태 모델이 아닙니다.

## 독립 출력

```json
{"timestamp_s": 4.2, "drowsiness": "suspected", "attention": "forward", "action": "unknown", "source": "mediapipe_ear_pose_v1"}
```

normal은 규칙 경고 미발생을 의미하며 각성 보증이 아닙니다. attention은 얼굴 방향 프록시입니다. 행동은 체크포인트가 없으면 unknown, 연결 시 매 프레임 새 추론을 수행하고 낮은 softmax 점수에서는 보류합니다. softmax는 확률 보정이 된 신뢰도가 아닙니다.

실제 영상 검증 범위와 남은 한계는 [검증 기록](VALIDATION.md)을 참고하세요.
