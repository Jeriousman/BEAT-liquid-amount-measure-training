"""
인사모듈 앞 카메라의 사진이 찍힌다 
"""

import paramiko
#import time

# host = "192.168.190.19" 이전 주 
host = "192.168.190.25"
username = "sdt-beat"
password = "sdt_beat"

# SSH 클라이언트 생성
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    # SSH 연결
    client.connect(host, username=username, password=password)
    
    #start = time.time()
    # 원격 명령어 실행
    stdin, stdout, stderr = client.exec_command("python Z:\cam_test_beverage.py")
    #end = time.time()

    #print(end-start)
    # 결과 출력
    print(stdout.read().decode())
    print(stderr.read().decode())

finally:
    client.close()  # 연결 종료

# pyth