




import glob
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import pickle
from datetime import datetime
import traceback
import logging.handlers
"""
음료정량감지 기존로직, 기존로직 + 새로운 로직 추가 
예외처리 코드 업데이트 
만약 양산 시 모든 부스에 올인원으로 한번에 로직이 적용되기 힘들때, 모든 부스에서 진행해야 하는 일은,

1. 각 부스 2개의 커피 머신에서 찍은 그 이미지로 커피컵 마스크 데이터를 생성한다.
2. 약 250번째 라인에서 inflection_points에 대한 로직이 있는데,  x < 1195 and x > 1120으로 되어있지만, 모든 부스에서 이렇게 적용할 수 있는지 gradient확인을 해보아야 한다.
3. 
"""

logger = logging.getLogger("Liquid_quantity_calculation")
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
log_max_size = 1024000
log_file_count = 3
log_fileHandler = logging.handlers.RotatingFileHandler(
        filename=f"/home/sdt/workspace/mlmv/liquid_amount/logs/liquid_cal.log",
        maxBytes=log_max_size,
        backupCount=log_file_count,
        mode='a')

log_fileHandler.setFormatter(formatter)
logger.addHandler(log_fileHandler)



######################################################
######This is what works now##########################
######################################################
def crop_ROI(image_path, mask_path):
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        
        mask[mask > 1] = 1
        masked_image_ROI = image*mask
        return masked_image_ROI
    except Exception as e:
        print(f"[ERROR] crop_ROI: {e}")
        logger.info(f"[ERROR] crop_ROI: {e}")
        traceback.print_exc()
        return None
    

# img_path = "/home/sdt/workspace/hojun/beat/liquid_amount_analysis/data/hot-americano.jpg"
# mask_path = "/home/sdt/workspace/hojun/beat/liquid_amount_analysis/data/hot-americano-mask-bottom.jpg"

now = datetime.now()
start_time = time.time()

import cv2

# 이미지 불러오기 (컬러)
# img_path = "/home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13__iced_2025-07-23 13:25:03.477713.jpg"
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg"
# mask_path = "/home/sdt/workspace/mlmv/liquid_amount/p13_iced_mask.jpg"
mask_path = "/home/sdt/workspace/mlmv/liquid_amount/masks/p13_mask_gripper_closed_loose.jpg"

rgb_img = cv2.imread(img_path)
# mask_img = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/P13_mask_new_20250711.jpg")
mask_img = cv2.imread(mask_path)



mask_img_gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
plt.imshow(mask_img)
plt.imshow(mask_img_gray)

nonzero_count_dict = {}
for i, mask_info in enumerate(mask_img_gray[:,1]):
    # print(i)
    nonzero_count_dict[i] = np.count_nonzero(mask_img[i,:])

max_key = max(nonzero_count_dict, key=nonzero_count_dict.get)
nonzero_count_dict[max_key]

mask_edges = np.where(mask_img_gray[max_key,:-1] != mask_img_gray[max_key, 1:])[0]



mask_img
nonzero_count_dict_vertical = {}
for i, mask_info in enumerate(mask_img_gray[1,:]):
    # print(i)
    nonzero_count_dict_vertical[i] = np.count_nonzero(mask_img[:,i])

max_key = max(nonzero_count_dict_vertical, key=nonzero_count_dict_vertical.get)

mask_edges_vertical = np.where(mask_img_gray[:-1, max_key] != mask_img_gray[1:, max_key])[0]



im = cv2.imread(img_path)
##Grad mean filtering
img_ROI = cv2.circle(img=im, center=(int(1000), max_key), radius=5, color=(0, 255, 0), thickness=-1)

img_ROI = cv2.circle(img=im, center=(mask_edges[0], max_key), radius=5, color=(0, 255, 0), thickness=-1)
img_ROI = cv2.circle(img=im, center=(mask_edges[-1], max_key), radius=5, color=(0, 255, 0), thickness=-1)
plt.imshow(img_ROI)




# np.mean(th_edges[:, max_key])

# plt.imshow(mask_img)

# 이미지 크기 맞추기 (img1 기준으로)
# rgb_img = cv2.resize(rgb_img, (mask_img.shape[1], mask_img.shape[0]))

# 알파 블렌딩: img1 * alpha + img2 * beta + gamma
alpha = 0.7  # img1 비중
beta = 1.0 - alpha  # img2 비중
blended = cv2.addWeighted(rgb_img, alpha, mask_img, beta, 0)
plt.imshow(blended)





def scharr_edge_detection(image):
    try:
        ## Convert to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        ## Apply Scharr operator to find the x and y gradients
        Gx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
        Gy = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    
        ## Compute the gradient magnitude
        gradient_magnitude = cv2.magnitude(Gx, Gy)
        return gradient_magnitude

    except Exception as e:
        print(f"[ERROR] scharr_edge_detection: {e}")
        logger.info(f"[ERROR] scharr_edge_detection: {e}")
        traceback.print_exc()
        return None




def main(img):
    
    if img is None:
        print("Error: Image not found.")
        return None, None 
    try:
        ## Detect edges using Scharr operator
        edges = scharr_edge_detection(img) ## 물체의 겉면의 컨투어만 따내기 위한 노력
        if edges is None:
            raise ValueError("Scharr edge detection failed. edges is None.")
        _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano, ## 더 찐하게 컨투어만 남기기 위해 BINARY로 edge 필터링
        return edges, th_edges
    except Exception as e:
        print(f"error in either loading image or scharr_edge_detection: {e}")
        logger.info(f"error in either loading image or scharr_edge_detection: {e}")
        traceback.print_exc()
        return None, None


import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 이미지 로드
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg"
image = cv2.imread(img_path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 2. 블러 및 이진화 (커피와 컵을 구분할 수 있게)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, thresh = cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY_INV)  # 액체가 어두운 경우

# 3. 윤곽선 찾기 (모든 계층)
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# 4. 컵과 액체 contour 분리: 면적 기준으로 가장 큰 contour 2개
contours = sorted(contours, key=cv2.contourArea, reverse=True)

if len(contours) < 2:
    print("윤곽선이 충분하지 않음")
    exit()

cup_contour = contours[0]
liquid_contour = contours[1]

# 5. 컵과 액체의 bounding box 계산
x1, y1, w1, h1 = cv2.boundingRect(cup_contour)     # 컵 전체
x2, y2, w2, h2 = cv2.boundingRect(liquid_contour)  # 액체

# 6. 액체 높이 비율 계산
cup_height = h1
liquid_height = h2
fill_ratio = liquid_height / cup_height

# 7. 정량 여부 판단 (예: 80% 이상이면 정량)
is_full = fill_ratio >= 0.8

# 8. 시각화
output = image.copy()
cv2.rectangle(output, (x1, y1), (x1 + w1, y1 + h1), (255, 0, 0), 2)  # 컵
cv2.rectangle(output, (x2, y2), (x2 + w2, y2 + h2), (0, 255, 0), 2)  # 액체

cv2.putText(output, f"Fill: {fill_ratio*100:.1f}%", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
cv2.putText(output, "Full" if is_full else "Not Full", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# matplotlib 출력
plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.title("Cup Fill Estimation")
plt.axis("off")
plt.show()





import cv2
import numpy as np
import matplotlib.pyplot as plt
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg"
# 이미지 읽기
image = cv2.imread(img_path)

# 이미지 크기 줄이기 (원하면)
# image = cv2.resize(image, (640, 480))

# 컵 주변 관심영역 자르기 (ROI)
h, w = image.shape[:2]
roi = image[int(h*0.55):int(h*0.95), int(w*0.35):int(w*0.65)]  # 컵만 포함하는 영역
plt.imshow(roi)
# 그레이스케일 변환
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

# 블러 처리 → 노이즈 제거
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 임계값 처리 → 액체가 어두우므로 이진화
_, binary = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)

# 윤곽선 추출
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 면적 기준으로 가장 큰 contour = 액체 영역일 가능성 높음
if len(contours) == 0:
    print("윤곽선 없음")
    exit()

liquid_contour = max(contours, key=cv2.contourArea)

# 바운딩 박스 계산
x, y, w, h = cv2.boundingRect(liquid_contour)

# 컵 전체 높이 (ROI 기준)
cup_height = roi.shape[0]
liquid_height = h

# 비율 계산
fill_ratio = liquid_height / cup_height

# 결과 이미지 시각화
output = roi.copy()
cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.putText(output, f"{fill_ratio*100:.1f}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

# 출력
plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.title("Detected Liquid Level in Cup")
plt.axis('off')
plt.show()




import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 이미지 로드
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg"
image = cv2.imread(img_path)
original = image.copy()
# 2. 그레이스케일 & 블러 처리
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 3. 컵 검출 (밝은 물체)
_, cup_mask = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY)
contours, _ = cv2.findContours(cup_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cup_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(cup_contour)
cup_roi = original[y:y+h, x:x+w]

# 4. 컵 내부에서 어두운 부분(액체) 추출
gray_roi = cv2.cvtColor(cup_roi, cv2.COLOR_BGR2GRAY)
_, liquid_mask = cv2.threshold(gray_roi, 80, 255, cv2.THRESH_BINARY_INV)  # 어두운 부분 강조

# 5. 액체 윤곽선 찾기
liquid_contours, _ = cv2.findContours(liquid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 6. 가장 위쪽(y값이 작은) contour 추출
top_contour = None
top_y = h + 1  # ROI 높이보다 큰 값으로 초기화

for cnt in liquid_contours:
    ys = cnt[:, 0, 1]  # y 좌표만 추출
    min_y = np.min(ys)
    if min_y < top_y:
        top_y = min_y
        top_contour = cnt

# 7. 시각화
if top_contour is not None:
    cv2.drawContours(cup_roi, [top_contour], -1, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(cup_roi, cv2.COLOR_BGR2RGB))
plt.title("Liquid Surface Contour (Top Line)")
plt.axis("off")
plt.show()






import cv2
import numpy as np
import matplotlib.pyplot as plt

# === 이미지 불러오기 ===
image = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg")
orig = image.copy()

# === 그레이스케일 & 블러 ===
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# === 컵 외곽 추출 (밝은 컵 기준) ===
_, binary = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# === 가장 큰 contour -> 컵으로 간주 ===
cup_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(cup_contour)
cup_roi = image[y:y+h, x:x+w]

# === 컵 내부에서 커피 수면 감지 (어두운 영역) ===
gray_roi = cv2.cvtColor(cup_roi, cv2.COLOR_BGR2GRAY)
_, coffee_mask = cv2.threshold(gray_roi, 90, 255, cv2.THRESH_BINARY_INV)

# === 커피 윤곽선들 중 가장 위쪽 contour 찾기 ===
liquid_contours, _ = cv2.findContours(coffee_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
top_y = h + 1
top_contour = None

for cnt in liquid_contours:
    ys = cnt[:, 0, 1]
    min_y = np.min(ys)
    if min_y < top_y:
        top_y = min_y
        top_contour = cnt

# === 수면 contour 시각화 및 정량 판단 ===
if top_contour is not None:
    cv2.drawContours(cup_roi, [top_contour], -1, (0, 255, 0), 2)
    ratio = top_y / h
    print(f"✅ 커피 높이 비율 (1=가득): {1 - ratio:.2f}")

    # 예: 컵의 60% 이상 차면 정량으로 간주
    if ratio < 0.4:
        print("☕ 정량입니다.")
    else:
        print("⚠️ 정량보다 적습니다.")
else:
    print("❌ 커피 수면을 찾을 수 없습니다.")

# === 결과 시각화 ===
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(cup_roi, cv2.COLOR_BGR2RGB))
plt.title("Detected Coffee Surface")
plt.axis("off")
plt.show()





import cv2
import numpy as np
import matplotlib.pyplot as plt

# 이미지 경로
image_path ="/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-01 13:12:47.596682.jpg"

# 1. 이미지 읽기
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # 2. 블러링 후 엣지 검출
# blurred = cv2.GaussianBlur(gray, (5, 5), 0)
# edges = cv2.Canny(blurred, 50, 150)
edges, th_edges = main(gray)

# 3. 컨투어 찾기
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 4. 수평선 후보 필터링
horizontal_contours = []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = w / float(h + 1e-5)  # 0 division 방지
    if aspect_ratio > 5 and w > 50:  # 충분히 길고 얇은 라인
        horizontal_contours.append(cnt)

# 5. 결과 이미지에 수평선 후보 그리기
result = img_rgb.copy()
cv2.drawContours(result, horizontal_contours, -1, (0, 255, 0), 2)

# 6. 시각화
plt.figure(figsize=(10, 8))
plt.imshow(result)
plt.title('Detected Horizontal Contours (Possible Liquid Line)')
plt.axis('off')
plt.show()



##########################################################################################################################################



import cv2
import numpy as np
import matplotlib.pyplot as plt

# 이미지 경로
img_path = '/mnt/data/p15_iced_2025-07-28 10:49:05.481651.jpg'
image = cv2.imread(img_path)

# 1. 그레이스케일 변환
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 2. 블러 처리
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 3. 에지 검출
edges = cv2.Canny(blur, 50, 150, apertureSize=3)

# 4. Hough Line Transform으로 선 검출 (rho, theta, threshold)
lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=20)

# 복사본 이미지 (결과 시각화를 위함)
result_img = image.copy()
line_points = []

# 5. 수평선만 필터링
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(y2 - y1) / (abs(x2 - x1) + 1e-5)  # 기울기
        if angle < 0.2:  # 수평선 판단 기준 (기울기 매우 작음)
            line_points.append(((x1, y1), (x2, y2)))
            cv2.line(result_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# 6. 가장 위쪽 수평선 찾기 (y 좌표 기준으로 가장 작은 값)
if line_points:
    top_line = min(line_points, key=lambda pt: min(pt[0][1], pt[1][1]))
    x_top = (top_line[0][0] + top_line[1][0]) // 2
    y_top = (top_line[0][1] + top_line[1][1]) // 2
    cv2.circle(result_img, (x_top, y_top), 8, (0, 0, 255), -1)
    print(f"📍 수평선 좌표: ({x_top}, {y_top})")
else:
    print("❌ 수평선을 찾지 못했습니다.")

# 결과 출력
plt.figure(figsize=(10, 8))
plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
plt.title("Detected horizontal line with marked point")
plt.axis("off")
plt.show()


##########################################################################################################################################
if __name__ == "__main__":

    coffee_type = "iced" ##iced ##hot
    p_point = 'p15'
    mask_path = f"/home/sdt/workspace/mlmv/liquid_amount/masks/{p_point}_mask_gripper_closed_loose.jpg"
    result_dir = f'/home/sdt/workspace/mlmv/liquid_amount/{p_point}_{coffee_type}_result_new'
    for img_path in glob.glob(f'/home/sdt/workspace/mlmv/liquid_amount/{p_point}_{coffee_type}_image/*'):
        try:
            mask_path = mask_path
            img_ROI = crop_ROI(image_path="/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-07-28 10:51:01.091399.jpg",
                    mask_path=mask_path)
            if img_ROI is None:
                print(f"img_ROI is None")
                continue

            edges, th_edges = main(img_ROI)
            plt.imshow(edges)
            plt.imshow(th_edges)
            plt.imshow(img_ROI)

            if edges is None:
                print(f"edges is None")
                continue

            grad_list = []
            grad_dict = {}
            inflection_points_with_val = {}
            inflection_points = []
            nonzeros =  {}


            plt.imshow(th_edges)
            ###컨투어로 바깥 윤곽선 그리기 
            th_edges = th_edges.astype(np.uint8)
            contours, _ = cv2.findContours(th_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) ### 가장 바깥쪽 컨투어만 가져옴
            # contours, hierarchy = cv2.findContours(th_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) ##TREE는 안의 컨투어도 가져옴




            # 빈 이미지 생성 (윤곽선 그릴 용도, 흑백)
            contour_img = np.zeros_like(th_edges)
            # 윤곽선 그리기 (흰색 = 255)
            cv2.drawContours(contour_img, contours, -1, color=255, thickness=1)
            plt.imshow(contour_img)


            # for i, (cnt, hier) in enumerate(zip(contours, hierarchy[0])):
            #     parent = hier[3]  # hier = [next, previous, child, parent]
            #     if parent != -1:
            #         # 부모가 있다는 건 내부에 있는 contour
            #         cv2.drawContours(contour_img, [cnt], -1, color=255, thickness=2)
            #         if i == 2:
            #             break

            ###################################
            ############# latest single 4090 version
            for i in reversed(range(th_edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
                try:
                    grad_val = th_edges[i, int((th_edges.shape[1]/2))]
                    grad_val = float(th_edges[i, int(1000)])
                    v = np.count_nonzero(th_edges[i, int(mask_edges[0]):int(mask_edges[-1])])
                    nonzeros[i] = (v)
                    mask_edges_vertical

                    grad_list.append(grad_val)
                    if grad_val > 30.0:
                        print(f"{i, int((edges.shape[1]/2))}, value: {grad_val}")
                        # n+=1
                        img_ROI[i:i+4, int(edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                        # inflection_points_with_val.append((i, grad_val))
                        inflection_points_with_val[i] = grad_val
                        inflection_points.append(i)
                except Exception as e:
                    print(f"Loop over grad_val failed at i={i}: {e}")
                    logger.info(f"Loop over grad_val failed at i={i}: {e}")
                    traceback.print_exc()
                    continue





            ###################################
            ############# latest single 4090 version
            for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
                try:
                    # grad_val = th_edges[i, int((th_edges.shape[1]/2))]
                    grad_val = float(edges[i, int(1000)])
                    grad_list.append(grad_val)
                    if grad_val > 30.0:
                        print(f"{i, int((edges.shape[1]/2))}, value: {grad_val}")
                        # n+=1
                        img_ROI[i:i+4, int(edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                        # inflection_points_with_val.append((i, grad_val))
                        inflection_points_with_val[i] = grad_val
                        inflection_points.append(i)
                except Exception as e:
                    print(f"Loop over grad_val failed at i={i}: {e}")
                    logger.info(f"Loop over grad_val failed at i={i}: {e}")
                    traceback.print_exc()
                    continue

                # plt.imshow(img_ROI)
                
            cup_top_bottom = []
            for idx, grad_val in inflection_points_with_val.items():
                print(idx)
                if grad_val > 150 and idx < 1440 and idx > 999: ## for p15   
                    """
                    현재 부스에서 커피컵 가장 위쪽은 픽셀위치 1000이 넘지 않기 때문에 idx > 999로 설정하였다. 다른 부스에서 값이 많이 달라지는지 확인하여야 한다.
                    
                    """
                    cup_top_bottom.append(idx)
                    cup_top_bottom[0] ##cup bottom
                    cup_top_bottom[-1] ##cup top



            meaningful_inflection_points = []
            next_inflection_point_distance = {}
            # previous_inflection_point_distance = {}
            for i, (x, y) in enumerate(zip(inflection_points[:-1], inflection_points[1:])):
                # if meaningful_inflection_points[0] - x > 150: ##200
                print(f"x: {x}, y: {y}")
                next_inflection_point_distance[x] = x - y
                # previous_inflection_point_distance[x] = inflection_points[:-1][i-1] - x

                # print(f"{y}: {inflection_points_with_val[y]}")
                if p_point == 'p13':
                    
                    if x < 1195 and x > 1120: ##p15 iced americano
                
                        if x - y >= 3: ##60 ## 10 for iced americano
                        
                            meaningful_inflection_points.append(x) ##y좌표  p15 iced = 1135            
                    
                elif p_point == 'p15':
                    if x < 1195 and x > 1120: ##p15 iced americano
                
                        if x - y >= 3: ##60 ## 10 for iced americano
                        
                            meaningful_inflection_points.append(x) ##y좌표  p15 iced = 1135

                else:
                    meaningful_inflection_points.append(999) ##만약 제대로 안잡혔으면 그냥, 손님한테 제공할수 있도록 임의의 큰 숫자를 준다.

                im = cv2.imread(img_path)
                ##Grad mean filtering
                img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
                img_ROI = cv2.circle(img=im, center=(int(1000), 11100), radius=5, color=(0, 255, 0), thickness=-1)
                img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
                plt.imshow(img_ROI)

            
                
            if len(meaningful_inflection_points) != 1:
                print(f"Length: {len(meaningful_inflection_points)}")
                if coffee_type == 'iced':
                    ##############################
                    im = cv2.imread(img_path)
                    ##Grad mean filtering
                    img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
                    img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[-1]), radius=5, color=(0, 255, 0), thickness=-1)
                    img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
                    filename = img_path.split('/')[-1]#.strip('.jpg')
                    os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
                    cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
                    print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
                    plt.imshow(img_ROI)
                elif coffee_type == 'hot':
                    im = cv2.imread(img_path)
                    ##Grad mean filtering
                    img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
                    img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
                    img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
                    filename = img_path.split('/')[-1]#.strip('.jpg')
                    os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
                    cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
                    print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
                    plt.imshow(img_ROI)


            elif len(meaningful_inflection_points) == 1:
                print(f"Length: {len(meaningful_inflection_points)}")

                ##############################
                im = cv2.imread(img_path)
                ##Grad mean filtering
                img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
                img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
                img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
                filename = img_path.split('/')[-1]#.strip('.jpg')
                os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
                cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
                print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
                plt.imshow(img_ROI)

            
            else:
                print('Meaningful result was not detected.')


            """
            여기에다가 이제 픽셀갯수를 센 것을 거리로 환산한다.
            """
            num_of_pixel = meaningful_inflection_points[0] - cup_top_bottom[-1]
            mm_per_pixel = 0.21551724137931033 ##fixed            
            print('='*64)
            print(f'Number of pixel: {num_of_pixel}')
            print('='*64)
            print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
            print('='*64)
            print(f'Final distance: {0.21551724137931033*num_of_pixel}mm')
            finish_time = time.time()
            print('='*64)
            print(f'time taken: {finish_time - start_time} seconds')
            nowtime = datetime.now()
            # print(nowtime)
            # now_strf = now_datetime.strftime("%Y%m%d-%H%M%S")
            logger.info(f"Timestamp: {nowtime}, Distance: {0.21551724137931033*num_of_pixel} mm, Type: {coffee_type}, Location: {p_point}, Mask: {mask_path.split('/')[-1]}")
        
        except Exception as e:
            print(f"[FATAL ERROR] Processing failed for {img_path}: {e}")
            logger.info(f"[FATAL ERROR] Processing failed for {img_path}: {e}")
            traceback.print_exc()




















