import cv2
import time
from datetime import datetime
import json
import os
import traceback
def init_camera_settings(camera):
    CAP_PROP_AUTO_EXPOSURE = 0.75
    #CAP_PROP_EXPOSURE = -4
    CAP_PROP_BRIGHTNESS = 45
    CAP_PROP_CONTRAST = 40
    CAP_PROP_SATURATION = 25
    CAP_PROP_GAIN = 30
 
    # 정량감지 파라미터
    # CAP_PROP_AUTO_EXPOSURE = 0.25
    # CAP_PROP_EXPOSURE = -2
    # CAP_PROP_BRIGHTNESS = 2
    # CAP_PROP_CONTRAST = 2
    # CAP_PROP_SATURATION = 64
    # CAP_PROP_GAIN = 64

    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) 
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048) # 2048
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536) # 1536
    camera.set(cv2.CAP_PROP_FPS, 15)
    # camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
   
    camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)
    #camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)
    camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS)
    camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST)
    camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION)
    camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN)
    camera.read()  # Clear buffer
    camera.read()  # Clear buffer

    #print("CAP_PROP_BUFFERSIZE:", camera.get(cv2.CAP_PROP_BUFFERSIZE))
    #print(f'WIDTH: {camera.get(cv2.CAP_PROP_FRAME_WIDTH)}')
    #print(f'HEIGHT: {camera.get(cv2.CAP_PROP_FRAME_HEIGHT)}')
    #print(f'brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}')
    # print(f'contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}')
    # print(f'gain: {camera.get(cv2.CAP_PROP_GAIN)}')
    # print(f'saturation: {camera.get(cv2.CAP_PROP_SATURATION)}') 
    # print(f'auto_exporsure: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}') 
    # print(f'exporsure: {camera.get(cv2.CAP_PROP_EXPOSURE)}') 

    return camera


def capture_and_save_image(camera, filename):
    ret, frame = camera.read()
    # ret, frame = camera.read()
    # ret, frame = camera.read()
    print("ret1:", ret)

    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        #cv2.imwrite(filename, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(filename, frame)

    #end_t = datetime.now()
    #print(f"TIME: {end_t - cnt_t}")
    return ret, frame


def main():
    start = time.time()
    
    filename = f'Z:/0_robot_head_test.jpg'

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera = init_camera_settings(camera)
    # test
    #time.sleep(1)

    ret, frame = capture_and_save_image(camera, filename)
    end = time.time()
    print("time : ", end-start)

    camera.release()
    cv2.destroyAllWindows()
    time.sleep(1.5)

if __name__ == "__main__":
    try:
        main()
    except:
        print(traceback.format_exc())
