import cv2
import time
from datetime import datetime
import argparse
import json
import os
import logging

# 로그 설정
log_filename = "Z:/markers_offset.log"
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%y-%m-%d %H:%M:%S"
)

# def load_gain(p, path="Z:/markers_camera_gain.json"):
#     with open(path, "r") as f:
#         gain_map = json.load(f)
#     return gain_map.get(str(p)), gain_map

def load_gain_and_exposure(p, path="Z:/markers_camera_setting.json"):
    with open(path, "r") as f:
        gain_map = json.load(f)
    
    entry = gain_map.get(str(p))
    if entry is not None:
        return (entry.get("gain"), entry.get("exposure")), gain_map
    else:
        return (None, None), gain_map

def init_camera_settings(camera, gain, exposure):
    CAP_PROP_AUTO_EXPOSURE = 0.25
    CAP_PROP_EXPOSURE = exposure
    CAP_PROP_BRIGHTNESS = 40
    CAP_PROP_CONTRAST = 60
    CAP_PROP_SATURATION = 0
    CAP_PROP_GAIN = gain

    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) 
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024)
    camera.set(cv2.CAP_PROP_FPS, 15)
    # camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
   
    camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)
    camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)
    camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS)
    camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST)
    camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION)
    camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN)
    camera.read()  # Clear buffer

    print("CAP_PROP_BUFFERSIZE:", camera.get(cv2.CAP_PROP_BUFFERSIZE))
    print(f'brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}')
    print(f'contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}')
    print(f'gain: {camera.get(cv2.CAP_PROP_GAIN)}')
    print(f'saturation: {camera.get(cv2.CAP_PROP_SATURATION)}') 
    print(f'auto_exporsure: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}') 
    print(f'exporsure: {camera.get(cv2.CAP_PROP_EXPOSURE)}') 

    return camera

def print_camera_settings(camera):
    print('--------- print after init---------')
    print(f'brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}')
    print(f'contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}')
    print(f'gain: {camera.get(cv2.CAP_PROP_GAIN)}')
    print(f'saturation: {camera.get(cv2.CAP_PROP_SATURATION)}') 
    print(f'auto_exporsure: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}') 
    print(f'exporsure: {camera.get(cv2.CAP_PROP_EXPOSURE)}') 

def capture_and_save_image(camera, filename, p):
    #cnt_t = datetime.now()
    ret, frame = camera.read()
    # ret, frame = camera.read()
    # ret, frame = camera.read()

    print("ret1:", ret)
    # ret, frame = camera.read()
    # print("ret2:", ret)
    # time.sleep(1)
    # ret, frame = camera.read()
    # print("ret2:", ret)
    # ret, frame = camera.read()
    # print("ret2:", ret)

    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.imwrite(filename, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

        # 로그 기록
        logging.info(
            f"p: {p}, "
            f"Brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}, "
            f"Contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}, "
            f"Gain: {camera.get(cv2.CAP_PROP_GAIN)}, "
            f"Saturation: {camera.get(cv2.CAP_PROP_SATURATION)}, "
            f"Exposure: {camera.get(cv2.CAP_PROP_EXPOSURE)}, "
            f"Auto_exposure: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, "
            f"Saved_file: {filename}"
        )

    #end_t = datetime.now()
    #print(f"TIME: {end_t - cnt_t}")
    return ret, frame

def parse_args():
    parser = argparse.ArgumentParser(description="이미지 캡쳐")
    parser.add_argument("--p", type=int, required=True, help="티칭점")
    return parser.parse_args()

def main():
    start = time.time()
    args = parse_args()
    p = args.p
    (p_gain, p_exposure), gain_map = load_gain_and_exposure(p)

    if p_gain is None:
        print('티칭점 번호가 틀려 이미지 캡쳐 실패.')
        return

    filename = f'Z:/aruco_p_{p}.jpg'

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera = init_camera_settings(camera, p_gain, p_exposure)
    # test
    time.sleep(1)
    
    print_camera_settings(camera)

    ret, frame = capture_and_save_image(camera, filename, args.p)
    end = time.time()
    print("time : ", end-start)

    camera.release()
    cv2.destroyAllWindows()
    time.sleep(1.5)

if __name__ == "__main__":
    main()