# area model(v2p) fused ONNX — 12-03

## 결론
- `area_v2p_fused_up2.onnx` 하나를 Jetson에서 engine으로 만들면 됩니다. 앞뒤 처리(레터박스, NMS, proto 행렬곱, mask 업샘플)가 그래프 안에 있어, CPU에서 하던 area 후처리가 없어집니다.
- 원본 경로(지금 차의 `TrtSeg` yolo_raw, `area_up: 2`)와 **mask가 픽셀 단위로 완전히 같습니다**: 60 frame(12-01 원본 30, 12-02 lane_run bag 30) 다른 픽셀 0, 경계점·폭 검사 결과도 60/60 같음 [측정, 학교컴 onnxruntime FP32].
- NMS 후보가 많은 경우는 합성 입력 300회로 따로 확인: mask·검출 수 300/300 같음 [측정]. (실제 frame은 conf 0.3 넘는 후보가 4~14개뿐이라 NMS가 거의 일을 안 함)
- 학교컴 TensorRT 10.3 FP16으로 build 통과 [측정]. FP16 engine 출력도 FP32 기준과 IoU 최소 0.996, 평균 0.9999 (60장 중 33장은 다른 픽셀 0, 가장 많이 다른 장도 48,000 중 174픽셀, 검출 수 같음) [측정]. FP16 반올림 차이로, 지금 yolo_raw FP16 engine에도 있는 수준입니다.
- Jetson 속도는 아직 모릅니다 [미측정]. 아래 trtexec로 재 주세요.

## 1. Jetson에서 할 일 (주행하지 않을 때)
1. Drive `TT-02 SECOND PROJECT/jetson_area_1203/area_v2p_fused_up2.onnx` (11.8 MB, sha256 97f73df7…3ad0) 를 Jetson `~/tt02_claude/models/trt_1203/` 에 복사
2. engine 만들기 (한 줄):
```
/usr/src/tensorrt/bin/trtexec --onnx=/home/KNU/tt02_claude/models/trt_1203/area_v2p_fused_up2.onnx --fp16 --saveEngine=/home/KNU/tt02_claude/models/trt_1203/area_v2p_fused_up2_fp16.engine
```
3. 속도: `/usr/src/tensorrt/bin/trtexec --loadEngine=/home/KNU/tt02_claude/models/trt_1203/area_v2p_fused_up2_fp16.engine --duration=20` → GPU Compute Time median을 Hz로 환산(1000 / ms)해서 기존 `area_v2p_fp16.engine`(yolo_raw)과 비교
4. 아래 2절 patch 넣고 `colcon build`, yaml에 `area_engine_io: fused`, `area_engine: .../area_v2p_fused_up2_fp16.engine`

## 2. 코드 patch (2곳, 실차 미실행)
### trt_seg.py `TrtSegFused` — mask 1 px = 원본 몇 px 인지 읽기 (line fused는 지금과 똑같이 동작)
`__init__` 의 `self.roi0 = 480 - self.io["lane_mask"][0].shape[1]` 줄을 바꿈:
```python
        mh, mw = self.io["lane_mask"][0].shape[1:]
        self.st = 640 // mw                                    # 12-03: line fused 1 / area fused up2 2 (mask 1px = 원본 2px)
        self.roi0 = 480 - mh * self.st                         # 둘 다 180
```
`infer` 의 마지막 줄을 바꿈:
```python
        st = self.st
        return ((u * st + st // 2).astype(float), (v * st + st // 2 + self.roi0).astype(float)), info
```
st=1이면 `(u, v + roi0)` 그대로입니다. st=2면 지금 `TrtSeg(up=2)`가 내는 점 좌표(2u+1, 2v+181)와 같습니다.

### lane_points_node.py — area engine 종류 고르기
파라미터 (`P("area_conf", 0.3); P("area_up", 2)` 줄 옆):
```python
        P("area_engine_io", "yolo_raw")   # 12-03: fused = area_v2p_fused_up2 engine (conf 0.3·ROI 180·up 2 는 engine 에 고정)
```
엔진 로드 (`self.area = TrtSeg(g("area_engine"), ...)` 줄을 바꿈):
```python
                acls = TrtSegFused if g("area_engine_io") == "fused" else TrtSeg
                self.area = acls(g("area_engine"), names=list(g("area_names")))
```
on_img의 `self.area.infer(...)` 호출과 `area_edges` 이후는 그대로입니다(fused는 인자를 무시).
되돌리기: yaml `area_engine_io: yolo_raw` + 기존 `area_v2p_fp16.engine`.

## 3. 그래프 안 처리 (TrtSeg.infer 를 그대로 옮김)
| 단계 | 내용 |
|---|---|
| 입력 | `image` (1,480,640,3) uint8 RGB, 원본(왜곡 보정 전) |
| 앞 처리 | float 변환 → /255 → 위아래 80행 114 회색 레터박스 → (1,3,640,640) |
| model | `area_v2p.onnx` 그대로 이어 붙임 (sha256 671446eb…bf29, 바꾸지 않음) |
| NMS | 점수 top 100 → conf 0.3 → greedy NMS IoU 0.5 → 최대 20개. 고정점 반복 100번으로 펼침(정확히 greedy와 같음, plugin·동적 shape 없음) |
| mask | proto 65~139행 × 계수 행렬곱 → 상자 crop → 검출끼리 max → 2배 bilinear(half-pixel) → logit > 0 |
| 출력 | `lane_mask` (1,150,320) uint8 = 원본 180~479행, 1 px = 원본 2 px / `num_dets` (1,1) int32 |
- 출력 이름 `lane_mask`는 line fused와 맞추려고 그대로 둔 것입니다(내용은 주행 영역).
- conf·IoU·ROI·up은 engine에 고정입니다. 바꾸려면 `build_area_fused.py` 위쪽 값을 고쳐 다시 만듭니다.

## 4. 다른 판
| 파일 | 상태 |
|---|---|
| `area_v2p_fused_up2.onnx` | **추천**. 지금 차 설정(area_up 2)과 점까지 같음 |
| `area_v2p_fused.onnx` (up4, mask 300×640) | `TrtSegFused` 고치지 않고 바로 씀. mask는 up4 기준과 완전히 같지만, 점이 4배라 경계점이 지금 설정과 60%만 같고(폭 차 최대 8.7 mm, 사용 판단 60/60 같음) area_edges CPU 일이 늘어 학교컴에서 약 1.5배 느림 [측정]. 쓰지 않는 것을 추천 |
| ONNX NonMaxSuppression 판 | 학교컴 TensorRT 10.3에서 build 실패(data-dependent shape). 버림 |
- 11-30 line용 `build_seg_fused.py`는 학교컴·Drive에서 찾지 못해(Jetson에만 있는 것으로 봄) 이 도구는 새로 만들었습니다. line fused는 EfficientNMS_TRT plugin을 쓰고 이 area 판은 plugin 없이 NMS를 넣었습니다.

## 5. 학교컴 TensorRT 10.3 참고값 (RTX 3070, Jetson 아님 — 상대 비교만)
- 기존 `area_v2p.onnx` engine(후처리 CPU 따로): 약 275 Hz / fused up2 engine(후처리 포함): 약 176 Hz [측정, GPU 실행만, 200회 median]. 그래프 안 NMS·mask가 GPU에서 일을 더 하지만 CPU 후처리(행렬곱, NMS, resize)가 통째로 빠집니다.
- Jetson에서는 둘 다 훨씬 느립니다. 1절 3번 trtexec 값으로 판단해 주세요.

## 6. 파일 (학교컴 `label_1124/drivable_1202/fused_1203/`)
- `build_area_fused.py` 만들기 / `verify_area_fused.py` 60 frame 비교(csv: `verify_area_fused.csv`) / `stress_nms.py` NMS 합성 시험 / `pick_frames.py` 검증 frame 고르기(`frames/`)


