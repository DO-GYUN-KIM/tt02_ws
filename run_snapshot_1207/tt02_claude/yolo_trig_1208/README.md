# 12-08 회피 시작 조건 = YOLO 상자 + 차선 따라 휘는 띠 (Jetson 에 아직 안 올림)

바뀐 파일 (모두 `tt02_ws_song3_src/tt02_mission_test/` 안)
- `tt02_mission_test/trigger_core.py` (새 파일): 시작 판단 로직. avoid_node 와 학교컴 녹화 재생이 같은 코드를 씀
- `tt02_mission_test/box_det_node.py` (새 파일): det_v8c TensorRT -> `/det/boxes`, `/det/hz`
- `tt02_mission_test/avoid_node.py`: `trigger_mode`(lidar/yolo/yolo_lidar), `trigger_band`(lane/straight), `/avoid/trigger` 출력
- `tt02_mission_test/common.py`: LaneObs 가 차로 곡선 [e0, psi0, k0, k1] 전체를 기억
- `config/avoid.yaml`: 새 값 + `box_det` 묶음
- `launch/mission_test.launch.py`: `det:=true` (기본) 이면 avoid 와 같이 box_det 켬
- `setup.py`: `box_det_node` 실행 이름 추가 -> **colcon build 한 번 필요** (symlink 빌드라도 새 실행 파일은 빌드해야 생김)
- `test/test_trigger_core.py`: 단위 시험 9개

되돌리기: avoid.yaml `trigger_mode: lidar`, `trigger_band: straight`, launch `det:=false` = 12-07 동작과 같음

## Jetson 에서 할 일 (도균 허락 뒤)
1. 엔진 만들기 (차 안 움직임, GPU 만 씀, 수 분)
   ```
   mkdir -p ~/tt02_claude/trt_1208 && cd ~/tt02_claude/trt_1208
   # det_v8c.onnx 를 학교컴 label_1124\cone_1206\jetson_det_v8c_1206\ 에서 복사 (sha256 d56f67ea...5911)
   /usr/src/tensorrt/bin/trtexec --onnx=det_v8c.onnx --saveEngine=det_v8c_fp16.engine --fp16
   ```
2. 코드 넣기: 위 파일을 `~/tt02_ws_song3/src/tt02_mission_test/` 에 덮어쓰기 전에 백업
   (`tar czf ~/tt02_claude/backup_song3_mission_test_pre_yolo_1208.tgz -C ~/tt02_ws_song3/src tt02_mission_test`),
   `cd ~/tt02_ws_song3 && colcon build --symlink-install --packages-select tt02_mission_test`
3. 부하 재기 (바퀴 들고, dry_run): `ros2 launch tt02_mission_test mission_test.launch.py mission:=avoid` + 녹화에 `/det/hz /det/boxes /avoid/trigger` 추가,
   tegrastats 로 CPU. 볼 것: `/det/hz` 첫 값(Hz) 15 근처인지, 차선 Hz(`/lane_follow/debug` 주기)가 YOLO 없을 때보다 얼마나 떨어지는지
