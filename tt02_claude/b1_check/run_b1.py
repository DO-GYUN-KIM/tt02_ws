"""B1 주차 노드를 차 코드와 떨어진 곳에서 실행 (dry 재생용). 사용: python3 run_b1.py --ros-args --params-file park.yaml"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1pkg.park_run_node import main
main()
