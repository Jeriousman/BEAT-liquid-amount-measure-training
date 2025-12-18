import paramiko
#import time
import argparse

host = "192.168.190.25"
username = "sdt-beat"
password = "sdt_beat"

# 명령행 인자 설정
parser = argparse.ArgumentParser(description="ArUco 마커 인식 및 오프셋 계산")
parser.add_argument("--p", type=int, required=True, help="티칭점 P번호, eg: 0")
args = parser.parse_args()

# SSH 클라이언트 생성
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    # SSH 연결
    client.connect(host, username=username, password=password)
    
    #start = time.time()
    # 원격 명령어 실행
    stdin, stdout, stderr = client.exec_command(f"python Z:\cam_test_zeropoint.py --p {args.p}")
    #end = time.time()

    #print(end-start)
    # 결과 출력
    print(stdout.read().decode())
    print(stderr.read().decode())

finally:
    client.close()  # 연결 종료

# pyth