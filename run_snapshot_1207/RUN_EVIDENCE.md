# 12-07 song3 실주행 (s3 / s3fast / s3avoid) 실행본 근거

조사: 2026-12-07 19:40~ KST, Jetson(`localhost.localdomain`, user KNU)에서 읽기 전용으로 확인.
조사 시점에 ROS/PWM/주행 프로세스는 없었음 (`ps -ef | grep -Ei 'ros2|launch|pwm|drive|lane|avoid'` → 데스크톱 앱만).
이 폴더는 **백업**이다. 빌드·배포 대상이 아니며 main 에 병합하지 않는다.

## 폴더 구성
- `tt02_ws_song3_src/` = `~/tt02_ws_song3/src` 복사 (build/install/log/.git/__pycache__, *.engine/*.onnx/*.pt/*.trt/*.mcap/*.db3, 5 MB 초과 파일 제외).
  조사 시점 `~/tt02_ws_song3/src` 와 파일별 md5 전부 일치 (`md5sum -c`, 불일치 0).
- `tt02_claude/aliases.sh`, `aliases_song3.sh`, `aliases_song3.sh.bak_1207_fast`, `aliases_song3_fast.sh`, `rec_topics.txt`
- `tt02_claude/fast_song3/` = `fast.yaml`, `fast_1p5.yaml`, `_fast_common.py`, `lane_fast.launch.py`, `mission_fast.launch.py`
- `MD5SUMS.txt` = 이 폴더 모든 파일 md5

## 실행 체인 (확인)
`~/.bashrc` 210–211행: `source ~/tt02_claude/aliases.sh` → `source ~/tt02_claude/aliases_song3.sh`
(aliases_song3.sh 가 마지막에 aliases_song3_fast.sh 를 source)

| 명령 | 체인 |
|---|---|
| `s3` | `s3PWM_lane_run` → `T2_WS=~/tt02_ws_song3`, `T2_BAGS=~/tt02_claude/bags_song3` 로 `t2PWM_lane_run` → `_t2go lane run` (aliases.sh 616행 12-03 판) → `t2env` = `source ~/tt02_ws_song3/install/setup.bash`, `ROS_DOMAIN_ID=42` → `ros2 launch tt02_lane_follow lane_test.launch.py drive:=true camera:=false dry_run:=false run:=true` |
| `s3avoid` (17:44 이후) / `s3PWM_avoid_run` (직접 입력) | 같은 체인 → `ros2 launch tt02_mission_test mission_test.launch.py mission:=avoid camera:=false dry_run:=false run:=true` |
| `s3fast` / `s3avoidfast` | `T2_FAST_ON=1` + 인자 `fast` → 셸 함수 `ros2()` 가 `ros2 launch ~/tt02_claude/fast_song3/{lane,mission}_fast.launch.py` 로 바꿈 → `_fast_common.wrap()` 이 원래 launch 를 불러 노드 parameters 맨 뒤에 fast yaml 값 추가. 녹화 이름 끝 `_fast` |

- launch 가 읽는 설정: `tt02_bringup/config/tt02.yaml`, `tt02_bringup/config/vehicle.yaml`, `tt02_lane_follow/config/lane_test.yaml`, (avoid) `tt02_mission_test/config/avoid.yaml`, `lidar_odom.yaml`.
- `~/tt02_ws_song3` 는 **git 저장소가 아님** (HEAD/커밋 없음). 빌드 2026-12-04 15:03~15:04, `--symlink-install`: install → build → src 심볼릭 링크 (config, launch, python 패키지 egg-link). 따라서 src 를 고치면 다시 빌드 없이 바로 반영됨.
- 녹화 /rosout 의 로그 파일 경로가 전부 `/home/KNU/tt02_ws_song3/build/<pkg>/<pkg>/*.py` (→ src 심볼릭) 임을 확인:
  lane_run_1207_171655, avoid_run_1207_174332_fast15, avoid_run_1207_174415_fast15, lane_run_1207_174509_fast, avoid_run_1207_175046_fast.
- 노드: lane_points, lane_follow, lane_to_drive, drive, cmd_mux (+ avoid, lidar_odom). `~/.ros/log/2026-12-07-17-*/launch.log` 의 "process started" 와 일치.

## 오늘 바뀐 파일과 회차별 설정
`find ~/tt02_ws_song3/src -newermt '2026-12-07 00:00'` → 3개만:
- 13:46:47 `lane_test.yaml.bak_1207_v10` (area 엔진 v4 → v10 바꾸기 전 백업)
- 17:23:13 `lane_test.yaml.bak_1207_lat` (= 17:23 이전 실행본, md5 8684f9f1…)
- 17:23:13 `lane_test.yaml` (현재, md5 a0a95154…) — 차이 한 줄: `lat_offset: -0.08 → 0.0`

| lane_test.yaml | md5 | 사용 회차 (녹화 옆 사본 md5 로 확인) |
|---|---|---|
| lat_offset -0.08 (`.bak_1207_lat`) | 8684f9f111e419f3a8e8f4d79118c0aa | lane 142655, 142824, 142957, 171655, 171841, 171947, 172041, 172232 / avoid 171529, 171619, 171731 |
| lat_offset 0.0 (현재) | a0a951543e1a17466c5a27b8ceac993d | 17:23:35 이후 전부 (avoid 172335 ~ 175046_fast, lane 173108, 173908_fast15, 174030_fast15, 174509_fast) |

그 밖의 설정 (오늘 변경 없음, 녹화 옆 사본과 md5 일치):
- avoid.yaml e8495b4ee66d57a622d3ed376fba2d38 (12-04 14:42) — 19개 avoid 사본 동일
- vehicle.yaml 0276fdacf8056809a0d7552cff329e4e (12-04) — 31개 사본 동일
- tt02.yaml db4b445ff1625e3978c9c137cd376cc4 (mtime 12-04 10:22, 녹화 옆 사본 없음 → mtime 으로만 확인)
- lidar_odom.yaml 12b9ad726fd178cbc096dc614e064924 (12-04)

모델 (파일은 올리지 않음):
- area: `/home/KNU/tt02_claude/models/trt_1207/area_reviewed_v10_fused_up2_fp16.engine` 9,541,132 B, md5 9d836553e5fdbd14c0edb2561fd87358 (12-07 13:46)
- 선: `/home/KNU/tt02_claude/models/trt_1130/lane_seg_v4_fused_fp16.engine` 9,484,364 B, md5 e4173e6bff70b08e04bea7f6018d52e9
- /rosout 에 `lane_points: area model ONLY (fused): …trt_1207/area_reviewed_v10…` 로그 확인 (171655, 175046_fast). lane_source=area, tracker=perline, controller=PP2, corner_mode=inside.

## 속도(fast) 회차별 — 실제 적용값은 녹화로 확인
| 회차 | 이름이 말하는 것 | 실제 (/rosout, speed_mps 최대) |
|---|---|---|
| 일반 lane/avoid (예: 171655, 172232, 173108, 174618, 174945) | 기본 | lane_follow/speed_mps 최대 0.400, v_avoid=0.25 |
| lane_run_1207_174030_fast15 | 1.5배 | 최대 0.600 |
| avoid_run_1207_174332_fast15 | 1.5배 | v_avoid=0.375, 최대 0.600 |
| **avoid_run_1207_174415_fast15** | 1.5배 (fast_1p5.yaml 사본도 있음) | **v_avoid=0.5, 최대 0.800 → 실제는 2배(fast.yaml)** |
| lane_run_1207_174509_fast | 2배 | 최대 0.800 |
| avoid_run_1207_175046_fast | 2배 | v_avoid=0.5, 최대 0.800 |
| lane_run_1207_173908_fast15 | 1.5배 | **미확인** (녹화 미완결, 아래) |

설명: 17:44:00~02 에 `fast.yaml`(2배), `_fast_common.py`, `aliases_song3_fast.sh`, `aliases_song3.sh` 가 바뀜.
17:44:15 회차는 터미널에 남아 있던 예전 셸 함수로 시작해서 이름 `_fast15`·사본 `fast_1p5.yaml` 이 붙었지만,
launch 가 디스크에서 읽은 `_fast_common.py`(17:44:01 새 판, pyc 17:44:16)는 `fast.yaml` 을 읽음 → 실제 2배.

## 미완결 녹화 (metadata.yaml 없음, rosbag2 mcap 읽기 실패 "read failed")
avoid_run_1207_171731, **avoid_run_1207_172335**, avoid_run_1207_172638, lane_run_1207_171947, **lane_run_1207_173908_fast15**.
rec.log 에 "Recording stopped" 가 없음. 분석하려면 원본을 건드리지 말고 복사본에서 `ros2 bag reindex` 등으로 복구 필요 (이번엔 하지 않음).

## 확인하지 못한 것
1. **17:44 이전 `_fast_common.py`·`aliases_song3_fast.sh` 내용**: 백업 파일 없음, pyc 도 17:44:16 에 덮임, 이 Jetson 의 Claude 기록에도 없음.
   이 폴더의 두 파일은 17:44 이후 판이다. 17:44 이전 fast15 회차(173908, 174030, 174332)는 fast_1p5.yaml 값을 썼다는 것이
   녹화(속도 최대 0.6, v_avoid 0.375)와 녹화 옆 `*_fast_1p5.yaml` 사본(md5 88991cf8… = 현재 fast_1p5.yaml)으로 확인됨. 파일 내용 자체는 미확인.
   `lane_fast.launch.py`, `mission_fast.launch.py`, `fast_1p5.yaml` 은 17:23 이후 바뀌지 않음 (실행본과 같음).
2. **`aliases_song3.sh` 17:44 이전 판**: `.bak_1207_fast`(17:34 저장)는 s3avoid/s3fast 짧은 이름이 없는 판. 17:15~17:43 avoid 회차는 bash_history 상 `s3PWM_avoid_run` 직접 입력. 17:34~17:44 사이 중간 판(fast15 함수가 있던 판)은 백업 없음.
3. **bash_history 에 시각 없음** (HISTTIMEFORMAT 미설정, 여러 터미널이 섞임) → 명령과 회차 연결은 녹화 이름·시각·args.txt 로만 함.
4. `~/tt02_ws_song3` 는 git 이 아니어서 커밋 해시가 없음. 코드 동일성은 mtime(오늘 바뀐 코드 없음, src 패키지 mtime 12-04)과 이 백업의 md5 로만 보증.
5. tt02.yaml 은 녹화 옆 사본이 없어 mtime(12-04)으로만 "오늘 안 바뀜" 확인.
6. 17:51 이후 src·fast_song3·alias 변경 없음 (`find -newermt '2026-12-07 17:51'` 결과 없음) → 현재 트리 = 마지막 회차(175046_fast) 실행본.
7. 참고(원인 판단 아님): lane_run_1207_171655 /rosout 에 `lane_follow: /encoder/hz 가 안 들어옴 … 속도 0으로 둠` 경고가 1회 있음. 같은 녹화의 speed_mps 최대는 0.400.

## 비밀 정보 검사
`grep -rIl -i -E 'ghp_|gho_|github_pat_|BEGIN (RSA|OPENSSH|EC) PRIVATE|password|token|secret|api_key'` → 해당 파일 없음.
~/.ssh, ~/.config, .netrc, keyring 은 포함하지 않음.
