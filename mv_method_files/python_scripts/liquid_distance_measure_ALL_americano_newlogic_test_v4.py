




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
im = cv2.imread(img_path)
##Grad mean filtering
img_ROI = cv2.circle(img=im, center=(int(1000), max_key), radius=5, color=(0, 255, 0), thickness=-1)

img_ROI = cv2.circle(img=im, center=(mask_edges[0], max_key), radius=5, color=(0, 255, 0), thickness=-1)
img_ROI = cv2.circle(img=im, center=(mask_edges[-1], max_key), radius=5, color=(0, 255, 0), thickness=-1)
plt.imshow(img_ROI)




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




















