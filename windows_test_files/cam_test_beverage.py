

import cv2
import time
# import pprint
from datetime import datetime
import argparse

### INPUT by ML team
# id = 5
# filename = f'Z:/aruco_id_{id}.jpg'
# filename = f'Z:/25mm_20250331_1.jpg'
# filename = f'Z:/P13_iced_americano_20250331_4_1_290mm.jpg'
# filename = f'Z:/P15_hot_americano_20250331_4_2_mm.jpg'
# filename = f'Z:/P15_hot_americano_20250331_4_2_mm.jpg'
cnt_time = datetime.now()
filename = f'Z:/251120_test/ice_test_{cnt_time}.jpg'

#filename = f'Z:/hojun_test_1.jpg'

CAP_PROP_AUTO_EXPOSURE = 0.25
CAP_PROP_EXPOSURE = -2 #0
CAP_PROP_BRIGHTNESS = 2 #0 40
CAP_PROP_CONTRAST = 2 #40 20
CAP_PROP_GAIN = 64 #60 80
CAP_PROP_SATURATION = 64 #0 64


# CAP_PROP_AUTO_EXPOSURE = 0.25
# CAP_PROP_EXPOSURE = 1
# CAP_PROP_BRIGHTNESS = -2
# CAP_PROP_CONTRAST = 1
# CAP_PROP_GAIN = 4
# CAP_PROP_SATURATION = 32


# CAP_PROP_AUTO_EXPOSURE = 0.25
# CAP_PROP_EXPOSURE = -2 #0
# CAP_PROP_BRIGHTNESS = 2 #0 40
# CAP_PROP_CONTRAST = 2 #40 20
# CAP_PROP_GAIN = 64 #60 80
# CAP_PROP_SATURATION = 0 #0 64



# camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # ##현재 0.25 0: 자동, 0.25: 수동 설정 # 기존: 0.75 
# camera.set(cv2.CAP_PROP_EXPOSURE, -2)  #-2    #  ##현재 -2 노출 (일부 카메라는 음수 값 사용) # 기존: 0
# camera.set(cv2.CAP_PROP_BRIGHTNESS, 2) #50 ##현재 80 밝기 최대 # 기존: 80 ##숫자가 커지면 커질수록 밝아진다. 20으로 올려봐라 # Range: 0.0 to 1.0 (or different per camera)
# camera.set(cv2.CAP_PROP_CONTRAST, 3) #20  # ##현재 40 대비 최대 # 기존: 40 ##숫자가 작으면 작을수록 아주 완전한 대조가 이루어진다 (아주 진하게 어두워짐) # Range: 0.0 to 1.0 (or different per camera)
# camera.set(cv2.CAP_PROP_GAIN, 64) ## 숫자가 크면 클수록 밝아진다. 조명이 어두운 환경에서는 Gain을 증가시키면 이미지가 밝아지지만, 노이즈도 함께 증가할 수 있습니다. 일반적으로 카메라의 ISO 감도와 비슷한 개념으로 볼 수 있습니다.
# # camera.set(cv2.CAP_PROP_SATURATION, 64) #64 ##채도조절. 값이 낮을수록 색이 옅어지며, 0에 가까우면 흑백 이미지처럼 보일 수 있습니다. 값이 높아지면 색이 더 강렬하고 선명해집니다.



### import matplotlib.pyplot as plt
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

#print(cv2.getBuildInformation())
print("camera.isOpened() : ",camera.isOpened())

### Image Format Select
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) 
# camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))

### Set CAMERA PARAMETER
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536)
camera.set(cv2.CAP_PROP_FPS, 15)
# camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)	# Set Camera Buffer
camera.read()							# Buffer Clear

camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAP_PROP_AUTO_EXPOSURE)  # ##현재 0.25 0: 자동, 0.25: 수동 설정 # 기존: 0.75 
camera.set(cv2.CAP_PROP_EXPOSURE, CAP_PROP_EXPOSURE)  #호준님:-2; 염염님:0    #  ##현재 -2 노출 (일부 카메라는 음수 값 사용) # 기존: 0
camera.set(cv2.CAP_PROP_BRIGHTNESS, CAP_PROP_BRIGHTNESS) #호준님:32; 염염님:0   #현재 80 밝기 최대 # 기존: 80 ##숫자가 커지면 커질수록 밝아진다. 20으로 올려봐라 # Range: 0.0 to 1.0 (or different per camera)
camera.set(cv2.CAP_PROP_CONTRAST, CAP_PROP_CONTRAST) #호준님:20; 염염님:40   # ##현재 40 대비 최대 # 기존: 40 ##숫자가 작으면 작을수록 아주 완전한 대조가 이루어진다 (아주 진하게 어두워짐) # Range: 0.0 to 1.0 (or different per camera)
camera.set(cv2.CAP_PROP_SATURATION, CAP_PROP_SATURATION) #64 ##채도조절. 값이 낮을수록 색이 옅어지며, 0에 가까우면 흑백 이미지처럼 보일 수 있습니다. 값이 높아지면 색이 더 강렬하고 선명해집니다.
camera.set(cv2.CAP_PROP_GAIN, CAP_PROP_GAIN) ## 숫자가 크면 클수록 밝아진다. 조명이 어두운 환경에서는 Gain을 증가시키면 이미지가 밝아지지만, 노이즈도 함께 증가할 수 있습니다. 일반적으로 카메라의 ISO 감도와 비슷한 개념으로 볼 수 있습니다.

print(f'brightness: {camera.get(cv2.CAP_PROP_BRIGHTNESS)}') ##커지면 커질수록 밝아진다. 20으로 올려봐라 # Range: 0.0 to 1.0 (or different per camera)
print(f'contrast: {camera.get(cv2.CAP_PROP_CONTRAST)}')    # Range: 0.0 to 1.0 (or different per camera)
print(f'gain: {camera.get(cv2.CAP_PROP_GAIN)}') ## 조명이 어두운 환경에서는 Gain을 증가시키면 이미지가 밝아지지만, 노이즈도 함께 증가할 수 있습니다. 일반적으로 카메라의 ISO 감도와 비슷한 개념으로 볼 수 있습니다.
print(f'saturation: {camera.get(cv2.CAP_PROP_SATURATION)}') 
print(f'CAP_PROP_AUTO_EXPOSURE: {camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)}') 
print(f'CAP_PROP_EXPOSURE: {camera.get(cv2.CAP_PROP_EXPOSURE)}') 


## 1회 이미지 저장
count = 0 
# cnt_t = time.time()
cnt_t = datetime.now()
# while True:
#     ret, frame = camera.read()
#     print("ret : ", ret)
#     if count > 10:
#         break
#     if not ret:
#         count += 1
#         continue
#     print('Fail count:', count)
#     # cv2.imwrite('Z:/cenan/p13_hot_americano.jpg', frame)
#     # cv2.imwrite('Z:/cenan/hojun/p13_hojun_hot_new.jpg', frame)
#     cv2.imwrite(f'Z:/test_250326_{cnt_t}.jpg', frame)
#     break
ret, frame = camera.read()
print("ret : ", ret)
print('Fail count:', count)
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# cv2.imwrite(filename, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) 
cv2.imwrite(filename, frame) 

# end_t = time.time()
end_t = datetime.now()
print(f"TIME: {end_t - cnt_t}")

# for i in range(10):
# 	if not ret:
# 		count += 1
# 		continue
# 	print('Fail count:', count)
# 	cv2.imwrite('test_' + str(i+1) + '.jpg', frame)
    
camera.release()
cv2.destroyAllWindows()
