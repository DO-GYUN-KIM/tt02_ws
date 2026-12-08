#!/bin/bash
# 12-08 엔코더 stamp 수정 -> ~/tt02_ws_song4 에만 적용. song2/song3 는 건드리지 않음.
set -e
W=~/tt02_ws_song4; P=$(cd "$(dirname "$0")" && pwd)/enc_stamp.patch
cd $W/src
FILES=$(grep '^+++ b/' $P | sed 's#^+++ b/##')
BK=~/tt02_claude/backup_song4_pre_encstamp_1208.tgz
[ -f $BK ] || tar czf $BK $FILES
echo "백업: $BK"
patch -p1 --dry-run < $P >/dev/null && patch -p1 < $P
echo "적용 끝. 빌드: cd $W && colcon build --symlink-install --packages-select tt02_common tt02_drive tt02_lane_follow"
