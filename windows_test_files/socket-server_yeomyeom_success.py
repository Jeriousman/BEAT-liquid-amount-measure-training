import asyncio
import socket
import cv2
import time
import uuid
import logging


# 로거 생성
logger = logging.getLogger("my_logger")
logger.setLevel(logging.DEBUG)  # DEBUG, INFO, WARNING, ERROR, CRITICAL

# 파일 핸들러 설정
file_handler = logging.FileHandler("Z:/beat-cam-server/app.log", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)

# 포맷 설정
formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_handler.setFormatter(formatter)

# 핸들러 등록
logger.addHandler(file_handler)

# camera = cv2.VideoCapture(0) ##CAP_MSMF
# camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) ##CAP_MSMF
# camera = cv2.VideoCapture(0, cv2.CAP_MSMF) ##CAP_MSMF

# camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
# camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048)
# camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536)
# camera.set(cv2.CAP_PROP_FPS, 15)
# camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# 클라이언트 처리 함수
async def handle_client(reader, writer):
    addr = writer.get_extra_info('peername')
    logger.debug(f"클라이언트 {addr}가 연결되었습니다.")

    # 클라이언트로부터 데이터 받기
    data = await reader.read(100)
    logger.debug(f"클라이언트로부터 받은 데이터: {data.decode()}")
    decode_data = data.decode()
    if decode_data == "liquid":
        logger.debug("liquid")
        CAP_PROP_AUTO_EXPOSURE = 0.25
        CAP_PROP_EXPOSURE = -2
        CAP_PROP_BRIGHTNESS = 2
        CAP_PROP_CONTRAST = 2
        CAP_PROP_SATURATION = 64
        CAP_PROP_GAIN = 64

        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)
        camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)
        camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS)
        camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST)
        camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION)
        camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN)
    elif "zero" in decode_data:
        logger.debug("zero")
        decode_split = [x.strip() for x in decode_data.split("_")]
        gain_json = {
          "0":    30,
          "2":    30,
          "11":   30,
          "12":   60,
          "13":   60,
          "14":   60,
          "15":   60,
          "17":   60,
          "18":   30,
          "19":   30,
          "21":   30,
          "22":   60,
          "23":   120,
          "24":   120,
          "25":   120,
          "27":   60,
          "28":   30,
          "29":   30
        }
        
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        def init_camera_settings(camera, gain):
            CAP_PROP_AUTO_EXPOSURE = 0.25
            CAP_PROP_EXPOSURE = -4
            CAP_PROP_BRIGHTNESS = 40
            CAP_PROP_CONTRAST = 60
            CAP_PROP_SATURATION = 0
            CAP_PROP_GAIN = gain

            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) 
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536)
            camera.set(cv2.CAP_PROP_FPS, 15)
            # camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            camera.read()  # Clear buffer

            camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)
            camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)
            camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS)
            camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST)
            camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION)
            camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN)
            print("CAP_PROP_BUFFERSIZE:", camera.get(cv2.CAP_PROP_BUFFERSIZE))
            print(f'brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}')
            print(f'contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}')
            print(f'gain: {camera.get(cv2.CAP_PROP_GAIN)}')
            print(f'saturation: {camera.get(cv2.CAP_PROP_SATURATION)}') 
            print(f'auto_exporsure: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}') 
            print(f'exporsure: {camera.get(cv2.CAP_PROP_EXPOSURE)}') 

            return camera
        gain = gain_json[decode_split[1]]
        camera = init_camera_settings(camera, gain)


    # camera.read() # Buffer Clear

    ## 1회 이미지 저장
    count = 0
    u_key = uuid.uuid4()
    file_name = str(u_key) + ".jpg"
    while True:
        ret, frame = camera.read()
        ret, frame = camera.read()
        logger.debug(f"ret : {ret}")
        if count > 10:
            logger.debug("count break")
            break
        if not ret:
            count += 1
            logger.debug("ret continue")
            continue
        logger.debug('Fail count:', count)
        cv2.imwrite(f'Z:/beat-cam-server/images/{file_name}', frame)
        logger.debug(f'Z:/beat-cam-server/images/{file_name}')
        break

    # 클라이언트에게 메시지 보내기
    writer.write(bytes(file_name, 'utf-8'))
    await writer.drain()

    # 연결 종료
    logger.debug("클라이언트와의 연결을 종료합니다.")
    writer.close()
    #camera.release()
    await writer.wait_closed()


# 서버 설정 192.168.190.19
async def main():
    server = await asyncio.start_server(
        handle_client, '192.168.190.19', 65432)

    addr = server.sockets[0].getsockname()
    logger.debug(f"서버가 {addr}에서 대기 중입니다...")

    # 서버가 종료되지 않도록 대기
    async with server:
        await server.serve_forever()

# asyncio 이벤트 루프에서 서버 실행
asyncio.run(main())
