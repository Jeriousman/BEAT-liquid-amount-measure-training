import asyncio
import socket
import cv2
import time
import uuid
import argparse

# ------------------------------------------------------------------
# ------------------------------------------------------------------
# 신규로 추가한 코드 by 염염
def parse_args():
    parser = argparse.ArgumentParser(description="이미지 캡쳐")
    parser.add_argument("--p", type=int, required=True, help="티칭점")
    return parser.parse_args()

def load_gain(p, path="Z:/markers_camera_gain.json"):
    with open(path, "r") as f:
        gain_map = json.load(f)
    return gain_map.get(str(p))

args = parse_args()
p = args.p
gain = load_gain(p)

CAP_PROP_AUTO_EXPOSURE = 0.25
CAP_PROP_EXPOSURE = 1
CAP_PROP_BRIGHTNESS = 40
CAP_PROP_CONTRAST = 60
CAP_PROP_SATURATION = 0
CAP_PROP_GAIN = gain
# ------------------------------------------------------------------

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536)
camera.set(cv2.CAP_PROP_FPS, 15)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Set Camera Buffer

# ------------------------------------------------------------------
# ------------------------------------------------------------------
# 신규로 추가한 코드 by 염염
camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)
camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)
camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS)
camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST)
camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION)
camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN)
# ------------------------------------------------------------------

# 클라이언트 처리 함수
async def handle_client(reader, writer):
    addr = writer.get_extra_info('peername')
    print(f"클라이언트 {addr}가 연결되었습니다.")

    # 클라이언트로부터 데이터 받기
    data = await reader.read(100)
    print(f"클라이언트로부터 받은 데이터: {data.decode()}")
    camera.read()  # Buffer Clear

    ## 1회 이미지 저장
    count = 0
    u_key = uuid.uuid4()
    file_name = str(u_key) + ".jpg"
    while True:
        ret, frame = camera.read()
        ret, frame = camera.read() # 파라미터가 이미지에 적용안되는 문제 임시 해결
        print("ret : ", ret)
        if count > 10:
            break
        if not ret:
            count += 1
            continue
        print('Fail count:', count)
        cv2.imwrite(f'Z:/beat-cam-server/images/{file_name}', frame)
        break

    # 클라이언트에게 메시지 보내기
    writer.write(bytes(file_name, 'utf-8'))
    await writer.drain()  # 데이터가 클라이언트로 전송되기를 기다림

    # 연결 종료
    print("클라이언트와의 연결을 종료합니다.")
    writer.close()
    # camera.release()
    await writer.wait_closed()


# 서버 설정
async def main():
    server = await asyncio.start_server(
        handle_client, '192.168.190.25', 65432)

    addr = server.sockets[0].getsockname()
    print(f"서버가 {addr}에서 대기 중입니다...")

    # 서버가 종료되지 않도록 대기
    async with server:
        await server.serve_forever()


# asyncio 이벤트 루프에서 서버 실행
asyncio.run(main())

