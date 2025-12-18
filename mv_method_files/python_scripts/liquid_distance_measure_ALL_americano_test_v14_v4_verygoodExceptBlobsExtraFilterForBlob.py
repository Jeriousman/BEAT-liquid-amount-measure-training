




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
import sys


"""

위에서 아래로 가지말고, 아래에서 위로 가면서 RGB값을 확인하는 로직

음료정량감지 기존로직, 기존로직 + 새로운 로직 추가 
예외처리 코드 업데이트 
만약 양산 시 모든 부스에 올인원으로 한번에 로직이 적용되기 힘들때, 모든 부스에서 진행해야 하는 일은,

1. 각 부스 2개의 커피 머신에서 찍은 그 이미지로 커피컵 마스크 데이터를 생성한다.
2. 약 250번째 라인에서 inflection_points에 대한 로직이 있는데,  x < 1195 and x > 1120으로 되어있지만, 모든 부스에서 이렇게 적용할 수 있는지 gradient확인을 해보아야 한다.
3. 

v6는 아이스아메리카노에 다시 한번 필터링 하는 기능을 넣지 않았다. 그 기능이 더 좋지 않은 성능처럼 보이기 때문이다. v7에는 그 기능이 포함되어있다.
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




# img_path = "/home/sdt/workspace/mlmvn/beat/liquid_amount_analysis/data/hot-americano.jpg"
# mask_path = "/home/sdt/workspace/mlmvn/beat/liquid_amount_analysis/data/hot-americano-mask-bottom.jpg"

now = datetime.now()
start_time = time.time()

import cv2

# 이미지 불러오기 (컬러)
# img_path = "/home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13__iced_2025-07-23 13:25:03.477713.jpg"
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-06 14:19:33.132518.jpg"
img_path = "/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-13 15:29:33.472493.jpg"
# mask_path = "/home/sdt/workspace/mlmv/liquid_amount/p13_iced_mask.jpg"
mask_path = "/home/sdt/workspace/mlmv/liquid_amount/masks/p13_mask_gripper_closed_loose.jpg"

rgb_img = cv2.imread(img_path)
# mask_img = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/P13_mask_new_20250711.jpg")
mask_img = cv2.imread(mask_path)

# 알파 블렌딩: img1 * alpha + img2 * beta + gamma
alpha = 0.7  # img1 비중
beta = 1.0 - alpha  # img2 비중
blended = cv2.addWeighted(rgb_img, alpha, mask_img, beta, 0)
# plt.imshow(blended)



# mask_img_gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
# plt.imshow(mask_img)
# plt.imshow(mask_img_gray)

# nonzero_count_dict = {}
# for i, mask_info in enumerate(mask_img_gray[:,1]):
#     # print(i)
#     nonzero_count_dict[i] = np.count_nonzero(mask_img[i,:])

# max_key = max(nonzero_count_dict, key=nonzero_count_dict.get)
# nonzero_count_dict[max_key]

# mask_edges = np.where(mask_img_gray[max_key,:-1] != mask_img_gray[max_key, 1:])[0]
# im = cv2.imread(img_path)

# img_ROI = cv2.circle(img=im, center=(int(1000), max_key), radius=5, color=(0, 255, 0), thickness=-1)

# img_ROI = cv2.circle(img=im, center=(mask_edges[0], max_key), radius=5, color=(0, 255, 0), thickness=-1)
# img_ROI = cv2.circle(img=im, center=(mask_edges[-1], max_key), radius=5, color=(0, 255, 0), thickness=-1)
# plt.imshow(img_ROI)





# nonzero_count_dict_vertical = {}
# for i, mask_info in enumerate(mask_img_gray[1,:]):
#     # print(i)
#     nonzero_count_dict_vertical[i] = np.count_nonzero(mask_img[:,i])

# max_key = max(nonzero_count_dict_vertical, key=nonzero_count_dict_vertical.get)

# mask_edges_vertical = np.where(mask_img_gray[:-1, max_key] != mask_img_gray[1:, max_key])[0]

# im = cv2.imread(img_path)
# ##Grad mean filtering
# img_ROI = cv2.circle(img=im, center=(int(1000), max_key), radius=5, color=(0, 255, 0), thickness=-1)

# img_ROI = cv2.circle(img=im, center=(max_key, mask_edges_vertical[0]), radius=5, color=(0, 255, 0), thickness=-1)
# img_ROI = cv2.circle(img=im, center=(max_key, mask_edges_vertical[-1]), radius=5, color=(0, 255, 0), thickness=-1)
# plt.imshow(img_ROI)






# plt.imshow(mask_img)

# 이미지 크기 맞추기 (img1 기준으로)
# rgb_img = cv2.resize(rgb_img, (mask_img.shape[1], mask_img.shape[0]))





def scharr_edge_detection(image):

    ## Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    ## Apply Scharr operator to find the x and y gradients
    # Gx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    # Apply Scharr operator (y-direction only)
    Gy = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    # sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1)

    ## Compute the gradient magnitude
    # gradient_magnitude = cv2.magnitude(Gx, Gy)

    gradient_magnitude_y = cv2.convertScaleAbs(Gy)
    
    return gradient_magnitude_y





def main(img):
    
    if img is None:
        print("Error: Image not found.")
        return None, None 

    ## Detect edges using Scharr operator
    edges = scharr_edge_detection(img) ## 물체의 겉면의 컨투어만 따내기 위한 노력
    if edges is None:
        raise ValueError("Scharr edge detection failed. edges is None.")
    _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano, ## 더 찐하게 컨투어만 남기기 위해 BINARY로 edge 필터링
    return edges, th_edges



# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# img_path="/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-06 16:48:33.444300.jpg"
# # 이미지 읽기
# image = cv2.imread(img_path)
# gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# # # 블러 처리 (노이즈 감소)
# # blur = cv2.medianBlur(gray, 5)
# blob_img = cv2.imread(img_path)
# # 키포인트(방울 위치) 검출
# keypoints = detector.detect(blob_img)

# BlobDetector 파라미터 설정
params = cv2.SimpleBlobDetector_Params()

params.filterByArea = True
params.minArea = 1      # 최소 크기 (작은 점 검출)
params.maxArea = 30    # 최대 크기 (너무 큰 건 제외)
# Change thresholds
# params.minThreshold = 0
# params.maxThreshold = 160
params.filterByCircularity = False
params.filterByConvexity = False
params.filterByInertia = False
detector = cv2.SimpleBlobDetector_create(params)
# params.filterByColor = True
# params.blobColor = 0   # 0=어두운 점, 255=밝은 점

# # 결과 이미지에 그리기
# im_with_keypoints = cv2.drawKeypoints(
#     blob_img, keypoints, np.array([]), (0, 255, 0),
#     cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
# )
# plt.imshow(im_with_keypoints)



# cv2.imshow("Bubbles detected", im_with_keypoints)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


if __name__ == "__main__":

    coffee_type = "hot" ##iced ##hot
    p_point = 'p13'
    mask_path = f"/home/sdt/workspace/mlmv/liquid_amount/masks/{p_point}_mask_gripper_closed_loose.jpg"
    # result_dir = f'/home/sdt/workspace/mlmv/liquid_amount/{p_point}_{coffee_type}_result_new'
    pathh = "/home/sdt/workspace/mlmv/liquid_amount/new_data_hojun"
    # result_dir = f'/home/sdt/workspace/mlmv/liquid_amount/{p_point}_{coffee_type}_result_new'
    result_dir = f'{pathh}_result/{p_point}_{coffee_type}_result_new'



    # for img_path in glob.glob(f'/home/sdt/workspace/mlmv/liquid_amount/{p_point}_{coffee_type}_image/*'):
    for img_path in glob.glob(f'{pathh}/*'): 


        # print(img_path)       

        ## 모든 객체들을 초기화
        edges = None
        th_edges = None
        i = None
        rgb_img = None
        blob_img = None 
        blob_roi_left_loc = None 
        keypoints = None 
        coffee_blobs = None
        x = None
        y = None
        grad_list = None
        grad_dict = None
        all_inflection_points_with_val = None 
        grad_val = None 
        grad_img = None
        inflection_points = None
        inflection_points_subtract = None
        edges = None
        rgb_list = None
        rgb_points_subtract = None
        rgb_points = None
        rgb_points_dict = None
        points_to_subtract = None
        inflection_points_exclude_blobs = None 
        rgb_val = None
        rgb_points_exclude_blobs = None
        rgb_test_img = None 
        union_set = None
        result = None
        union_points = None
        union_img = None
        union_inflection_points = None
        all_inflection_points_with_val = None
        meaningful_inflection_points = None
        meaningful_inflection_points_grad_val = None
        idx = None
        cup_top_bottom = None 
        imggg = None
        filename = None
        w_buffer = None
        h_buffer = None
        h = None
        w = None


        try:


            img_path="/home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-27_13:51:35.390888_27mm.jpg"
            # img_path="/home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-26 16:27:49.495003_33mm.jpg"

        
            """
            1픽셀당 몇 mm인가? 

            <p13 hot>
            /home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-26 14:23:17.096717_30.5mm.jpg 
            1161-1014 = 147    30.5/147 = 0.20748299319727892
            /home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-26 16:51:21.059124_31mm.jpg 
            1157-1016 = 141  31/141 = 0.2198581560283688
            /home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-27_13:46:43.151095_29mm.jpg
            1156-1013= 143  29/143 = 0.20279720279720279
            /home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-08-27_13:51:35.390888_27mm.jpg
            1150-1015=135 27/135 = 0.2

            <p13 iced>
            /home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13_iced_2025-08-26 14:31:41.246425_35.5mm.jpg
            1184-1014 = 170 // 33.5/170 = 0.19705882352941176
            /home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13_iced_2025-08-26 15:06:44.200589_29.5mm.jpg
            1144-1013 = 131 // 29.5/131 = 0.22519083969465647
            /home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13_iced_2025-08-26 16:00:55.458606_20mm.jpg
            1120-1013 = 107 // 20/107 = 0.18691588785046728
            /home/sdt/workspace/mlmv/liquid_amount/p13_iced_image/p13_iced_2025-08-26 16:28:11.598153_21mm.jpg
            1105-1004 = 101 // 21/101 = 0.2079207920792079

            <p15 hot>
            /home/sdt/workspace/mlmv/liquid_amount/p15_hot_image/p15_hot_2025-08-26 13:58:14.030495_29mm.jpg
            1155-1014 = 141 // 29/141 = 0.20567375886524822
            /home/sdt/workspace/mlmv/liquid_amount/p15_hot_image/p15_hot_2025-08-26 14:16:02.303305_29mm.jpg
            1161-1015 = 146 // 29/146 = 0.19863013698630136
            /home/sdt/workspace/mlmv/liquid_amount/p15_hot_image/p15_hot_2025-08-26 14:22:50.998657_29mm.jpg
            1157-1014 = 143 // 29/143 = 0.20279720279720279
            /home/sdt/workspace/mlmv/liquid_amount/p15_hot_image/p15_hot_2025-08-26 16:51:00.324662_32mm.jpg
            1168-1014 = 154 // 32/154 = 0.2077922077922078

            <p15 iced>
            /home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-26 14:31:01.410955_31mm.jpg
            1142-1004 = 138 // 31/138 = 0.2246376811594203
            /home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-26 16:00:33.287795_29mm.jpg
            1157-1006 = 151 // 29/151 = 0.19205298013245034 
            /home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-26 16:10:08.660894_31mm.jpg
            1165-1005 = 160 // 31/160 = 0.19375
            /home/sdt/workspace/mlmv/liquid_amount/p15_iced_image/p15_iced_2025-08-26 16:27:49.495003_33mm.jpg
            1175-1005 = 170 // 33/170 = 0.19411764705882353
            """



            ## 마스크 부분만 잘라내어 ROI 이미지 생성
            img_ROI = crop_ROI(image_path=img_path,
                    mask_path=mask_path)
            

            ## ROI이미지로 gradient based edge와 이진화 edge 이미지 생성
            edges, th_edges = main(img_ROI)
            rgb_img = cv2.imread(img_path)
            # plt.imshow(rgb_img)
            # plt.imshow(edges)
            # plt.imshow(th_edges)


            # gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
            # plt.imshow(gray_img)

            blob_img = cv2.imread(img_path)

            ## 튄 커피 블롭 잡아내기 위한 ROI 범위 설정
            blob_roi_left_loc = 980
            blob_roi_right_loc = 1020
            blob_roi = blob_img[:, blob_roi_left_loc:blob_roi_right_loc]
            # plt.imshow(blob_img)
            # plt.imshow(blob_roi)

            ## 키포인트(방울 위치) 검출
            keypoints = detector.detect(blob_roi)
            coffee_blobs = []

            # ################################################ test ################################################
            # keypoints = detector.detect(blob_img)
            # kp_size_list = []
            # for kp in keypoints:
            #     kp_size_list.append(kp.size)
            # kp_size_list

            # dir(keypoints[0])
            # keypoints[0].size
            # # 결과 이미지에 그리기
            # coffee_blobs = []
            # # 결과 이미지에 그리기

            # blob_img = cv2.imread(img_path)
            # key__points = detector.detect(blob_img)
            # # key__points_img = cv2.drawKeypoints(
            # #     blob_img, key__points, np.array([]), (0, 255, 0),
            # #     cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            # # )
            # # plt.imshow(key__points_img)


            # for kp in key__points:

            #     x = int(kp.pt[0]) ##x축으로
            #     y = int(kp.pt[1]) ##y축으로 

            #     w = int(10) ##x축으로 
            #     h = int(10) ##y축으로

            #     if kp.size < 10:
            #         print(kp.size)

            #         # im_with_keypoints_roi = cv2.rectangle(blob_img, (x-w,y-h), (x+w,y+h), (255,0,0), 1) ## 
            #         # im_with_keypoints_roi = cv2.rectangle(blob_img, (x-w,y-h), (x+w,y+h), (255,0,0), 1) ## 좌측 상단 좌표, 우측 하단 좌표
            #         im_with_keypoints = cv2.circle(img=blob_img, center=(int(kp.pt[0]), int(kp.pt[1])), radius=3, color=(255, 0, 0), thickness=2)
            
            # plt.imshow(blob_img)
            #         # coffee_blobs.append([y-h, y+h, blob_roi_left_loc+x-w, blob_roi_left_loc+x+w]) ##h1,h,


            # rgb_mean =  {}
            # for i in reversed(range(gray_img.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
            #     # print(i)
            #     # grad_val = th_edges[i, int((th_edges.shape[1]/2))]
            #     # rgb_val = float(rgb_img[i, int(1000)-60:int(1000)+60].mean())

            #     # i = 1126
            #     # print(gray_img[i, 1000])
            #     rgb_val = float(gray_img[i, 900:1100].mean())
            #     # print(rgb_val)
            #     # print(rgb_val)
            #     rgb_mean[i] = rgb_val



            # 1162
            # rgb_img = cv2.imread(img_path)
            # gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
            # gray_img.shape

            # float(gray_img[1129, 900:1100].mean())
            # rgb_img = cv2.imread(img_path)
            # zz = cv2.circle(img=rgb_img, center=(1000, 1129), radius=1, color=(255, 0, 0), thickness=2)
            # plt.imshow(zz)
            # ############################################### test ################################################

            ## keypoints (탐지된 튄 커피 블롭) + 근처 영역 버퍼를 포함한 튄 커피 영역 저장
            for kp in keypoints:

                x = int(kp.pt[0]) ##x축으로
                y = int(kp.pt[1]) ##y축으로 
                print([x,y])

                # x = int(kp.pt[0] - kp.size/2)
                # y = int(kp.pt[1] - kp.size/2)
                w_buffer = int(8) ##x축으로 
                h_buffer = int(8) ##y축으로
                # blob_buffer = 3
                if 1140 > y > 700:
                    im_with_keypoints = cv2.circle(img=blob_img, center=(int(kp.pt[0]+blob_roi_left_loc), int(kp.pt[1])), radius=5, color=(0, 255, 0), thickness=2)
                    coffee_blobs.append([y-h_buffer, y+h_buffer, blob_roi_left_loc+x-w_buffer, blob_roi_left_loc+x+w_buffer]) ##h1,h,w1,w2 (in numpy)
                # # aa = cv2.rectangle(blob_img, (980+x,y), (980+x+w,y+h), (255,0,0), 5)
                # # blob_img[:, 980+x:980+x+w]
                # # if is_x_in_range = (x1 <= x <= x2) and is_y_in_range = ( <= y <= y2)
                # if 1140 > y > 700:
                #     # print([y, x+980])
                #     im_with_keypoints_roi = cv2.rectangle(blob_roi, (x-w-blob_buffer,y-h-blob_buffer), (x+w+blob_buffer,y+h+blob_buffer), (255,0,0), 1) ## 좌측 상단 좌표, 우측 하단 좌표
                        
                #     # im_with_keypoints = cv2.circle(img=blob_img, center=(int(kp.pt[0]), int(kp.pt[1])), radius=1, color=(255, 0, 0), thickness=2)
                #     # coffee_blobs.append(blob_img[y:y+h, 980+x:980+x+w])
                #     # print(y)
                #     if abs((blob_roi_left_loc+x+w) - 1000) < 5 or abs((blob_roi_left_loc+x-w) - 1000) < 5: ## 1000이 지금 측정하는 x축 기준이다. 1000에서 4픽셀보다 떨어진 것은 포함하지 말자. 
                #         print(blob_roi_left_loc+x-w+blob_buffer)

                #         coffee_blobs.append([y-h-blob_buffer, y+h+blob_buffer, blob_roi_left_loc+x-w-blob_buffer, blob_roi_left_loc+x+w+blob_buffer]) ##h1,h,w1,w2 (in numpy)
                #         # print([y, y-h])


            ## 커피 블롭 잡힌것 그려보기
            blob_img2 = cv2.imread(img_path)
            # im_with_keypoints = None
            for i in coffee_blobs:
                # zz = cv2.rectangle(blob_img, (i[0],i[2]), (i[1],i[3]), (255,0,0), 1)
                im_with_keypoints2 = cv2.rectangle(blob_img2, (i[2],i[0]), (i[3],i[1]), (255,0,0), 1)  ##(x1, y1), x2, y2) in cv2 기준 
            # plt.imshow(im_with_keypoints2)
            # plt.imshow(im_with_keypoints)




            # im_with_keypoints = cv2.circle(img=blob_img, center=(1005, 1030), radius=5, color=(0, 255, 0), thickness=2)
            # plt.imshow(im_with_keypoints)
            # plt.imshow(blob_img)
                # (x1, y1), (x2, y2) = rect
                
            # im_with_keypoints = cv2.drawKeypoints(
            #     blob_img, keypoints, np.array([]), (0, 255, 0),
            #     cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            # )
            # plt.imshow(im_with_keypoints)


            # plt.imshow(edges)
            # plt.imshow(th_edges)
            # plt.imshow(img_ROI)

            # if edges is None:
            #     print(f"edges is None")
            #     continue


            grad_list = []
            grad_dict = {}
            all_inflection_points_with_val = {}

            ## 전체 gradients 저장
            # for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
            for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
                grad_val = float(edges[i, int(1000)])
                all_inflection_points_with_val[i] = grad_val

            grad_img = cv2.imread(img_path)
            inflection_points = []
            inflection_points_subtract = []
            ###################################
            ############# latest single 4090 version
            # for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
            for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop

                # grad_val = th_edges[i, int((th_edges.shape[1]/2))]
                grad_val = float(edges[i, int(1000)])

                # float(edges[1095, int(1000)])
                # float(edges[1095-10:1095+10, int(1000)].mean())
                grad_list.append(grad_val)
                # print(i)
                print([grad_val, i])

                # if (grad_val > 110.0) and (i > 1100) and (i < 1180) and (not (coffee_blob[0]-5 < i < coffee_blob[1]+5)):
                # print([grad_val, i, coffee_blob[0], coffee_blob[1]])
                # if (grad_val > 130.0) and (1030 < i < 1180) and not (float(edges[i, int(1000)]) > float(edges[i-10:i+10, int(1000)].mean())):


                ## 경험적으로  125보다 높은 gradient가 행 1000 ~ 1400 사이에 오는 경우 커피 수면이 잘 잡아지는 것을 확인
                if (grad_val > 125.0) and (1000 < i < 1400) \
                    and (float(edges[i-10:i+10, int(1000)].mean()) < float(edges[i, 1000])) \
                    and (float(rgb_img[i-10:i+10, int(1000)].mean())+6< float(rgb_img[i, 1000].mean())):## and rgb_img[i, 1000].mean() < 100:
                    
                    # if i < 1200:
                    #     inflection_points.append(i)
                        # print(f'gradient value: {[i, grad_val]}')
                    #     print(f'rgb value: {rgb_img[i, 1000].mean()}')

                    print(f"idx: {i}, grad: {edges[i, 1000]}, ROI_grad: {float(edges[i-10:i+10, int(1000)].mean())}, RGB: {float(rgb_img[i, 1000].mean())}, ROI_RGB: {float(rgb_img[i-10:i+10, int(1000)].mean())}")
                    ## 
                    inflection_points.append(i)
                    # float(edges[1078, int(1000)])
                    # print(i)
                    # print(i)
                    # i = 1115

                ## 만약 위 조건문으로 걸러지지 않으면, 하나의 조건을 완화해서 커피 수면 포인트 잡기 위한 데이터 수집을 한다. 
                elif (grad_val > 125.0) and (1000 < i < 1400) \
                    and (float(edges[i-10:i+10, int(1000)].mean()) < float(edges[i, 1000])):

                    print(f"idx: {i}, grad: {edges[i, 1000]}, ROI_grad: {float(edges[i-10:i+10, int(1000)].mean())}, RGB: {float(rgb_img[i, 1000].mean())}, ROI_RGB: {float(rgb_img[i-10:i+10, int(1000)].mean())}")
                    inflection_points.append(i)
                    # i = 1092
                    # edges[i,1000]
                    # float(edges[i-10:i+10, int(1000)].mean())
                    # rgb_img[i,1000].mean()
                    # float(rgb_img[i-10:i+10, int(1000)].mean())
    
                    

                    # grad_img = cv2.imread(img_path)
                    # grad_img = cv2.circle(img=grad_img, center=(int(1000), 1133), radius=7, color=(0, 255, 0), thickness=-1)
                    # plt.imshow(grad_img)   

                ## 커피 블롭으로 잡힌것과 커피 수면 후보로 잡힌 지점들이 겹치는 부분이 있으면, 커피 블롭이라고 생각하고, 제외를 시킨다.
                for coffee_blob in coffee_blobs:   ##h1,h2,w1,w2 (in numpy)
                    # if (coffee_blob[0]<= i <= coffee_blob[1]) and ((900 < i < 1130) or (1200 < i < 1400)):
                    if (coffee_blob[0]<= i <= coffee_blob[1]) and (1130 < i < 1180):
                        inflection_points_subtract.append(i)

            ## inflection_points[0]는 커피 수면의 1순위 후보인데, 이 부분이 커피 블롭 부분에 있다면, 커피 블롭이 잘못하고 커피 수면을 제외시킬 수 있기 때문에, 이를 방지하도록 하고,
            if inflection_points[0] in inflection_points_subtract:
                print('if')
                inflection_points_exclude_blobs = inflection_points

            ## 그렇지 않으면, 커피 블롭 부분을 제외 시킨다.
            else:
                print('else')
                for i in reversed(range(edges.shape[0])): 

                    for coffee_blob in coffee_blobs:   ##h1,h2,w1,w2 (in numpy)
                        # if (coffee_blob[0]<= i <= coffee_blob[1]) and ((900 < i < 1130) or (1200 < i < 1400)):

                        if (coffee_blob[0]<= i <= coffee_blob[1]) and (900 < i < 1400):
                            inflection_points_subtract.append(i)

                        # print([grad_val, i, coffee_blob[0], coffee_blob[1]])
                        # print([coffee_blob[0], i, coffee_blob[1]])
                        # grad_img = cv2.circle(img=grad_img, center=(int(1000), 1100), radius=5, color=(0, 255, 0), thickness=-1)
                        # grad_img = cv2.circle(img=grad_img, center=(int(1000), 1180), radius=5, color=(0, 255, 0), thickness=-1)

                        # grad_img = cv2.circle(img=grad_img, center=(int(1000), i), radius=2, color=(0, 0, 255), thickness=-1)
                        # img_ROI[i:i+4, int(edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                        # inflection_points_with_val.append((i, grad_val))
                        # inflection_points_with_val[i] = grad_val





                        # inflection_points_exclude_blobs = set(inflection_points) - set(inflection_points_subtract)
                        # inflection_points_exclude_blobs = list(inflection_points_exclude_blobs)


                        # 속도 향상을 위해 inflections_subtract를 세트로 변환
                        points_to_subtract = set(inflection_points_subtract)
                        # 리스트 컴프리헨션으로 순서 유지하며 차집합 연산
                        inflection_points_exclude_blobs = [
                            point for point in inflection_points if point not in points_to_subtract
                        ]

                        len(inflection_points)
                        len(inflection_points_exclude_blobs)


            # grad_img = cv2.imread(img_path)
            # for point in inflection_points_exclude_blobs:
            #     grad_img = cv2.circle(img=grad_img, center=(int(1000), point), radius=2, color=(0, 255, 0), thickness=-1)
            # plt.imshow(grad_img)   


            grad_img = cv2.imread(img_path)
            grad_img = cv2.circle(img=grad_img, center=(int(1000), 1014), radius=4, color=(255, 0, 0), thickness=-1)
            grad_img = cv2.circle(img=grad_img, center=(int(1000), 1150), radius=4, color=(255, 0, 0), thickness=-1)
            plt.imshow(grad_img)
            
            
            


            rgb_test_img = cv2.imread(img_path)
            rgb_list = [] 
            rgb_points_subtract = []
            rgb_points = []
            rgb_points_dict = {}
            
            # test_img = cv2.circle(img=test_img, center=(int(1000), 1388), radius=8, color=(0, 255, 0), thickness=-1) ##연두
            # test_img = cv2.circle(img=test_img, center=(int(1000), 1005), radius=8, color=(0, 0, 255), thickness=-1) ##빨강
            for i in reversed(range(rgb_img.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
                # print(i)
                # grad_val = th_edges[i, int((th_edges.shape[1]/2))]
                # rgb_val = float(rgb_img[i, int(1000)-60:int(1000)+60].mean())

                # i = 1126

                rgb_val = float(rgb_img[i, int(1000)].mean())
                ## 밝기로도 필터링을 추가해준다. 이유: 너무 밝으면 아마 흰 컵 부분일 것이기 때문에.
                if rgb_val < 120 and i > 1070 and i < 1400: ## rgb_val < 135 --->밝기 135 이하면 아마 음료를 찾지 않을까 하는 생각.
                    rgb_list.append(rgb_val)
                    rgb_points.append(i)
                    for coffee_blob in coffee_blobs:   ##h1,h2,w1,w2 (in numpy)
                        if coffee_blob[0] <= i <= coffee_blob[1] and (1040 < i < 1400):
                            rgb_points_subtract.append(i)

                    # # neibor_rgb_val = float(rgb_img[i:i+8, int(1000)-8:1000+8].mean())
                    # neibor_rgb_val = float(rgb_img[i:i+1, int(1000)-60:1000+60].mean())
                    # # print([neibor_rgb_val, rgb_val, i])
                    # if neibor_rgb_val -1 < rgb_val: ## 그 점의 값이 양옆의 주변의 값의 평균보다 낮을 땐, 아마 튄 커피 점일 것일 수 있으니 이런 필터링을 한다.

                            # rgb_test_img = cv2.circle(img=rgb_test_img, center=(int(1000-60), i), radius=2, color=(255, 0, 0), thickness=-1)
                            # rgb_test_img = cv2.circle(img=rgb_test_img, center=(int(1000+60), i), radius=2, color=(255, 0, 0), thickness=-1)
                            # rgb_test_img = cv2.circle(img=rgb_test_img, center=(int(1000), i), radius=2, color=(0, 255, 0), thickness=-1)
                            # print([neibor_rgb_val, rgb_val, i])
                            # rgb_list.append(rgb_val)
                            # if grad_val > 40.0:
                            # print(f"{i, int((edges.shape[1]/2))}, value: {grad_val}")
                            # n+=1
                            # img_ROI[i:i+4, int(edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                            # inflection_points_with_val.append((i, grad_val))
                            # rgb_points_dict[i] = rgb_val
                            # rgb_points.append(i)



            # 속도 향상을 위해 inflections_subtract를 세트로 변환
            points_to_subtract = set(rgb_points_subtract)
            # 리스트 컴프리헨션으로 순서 유지하며 차집합 연산
            rgb_points_exclude_blobs = [
                point for point in rgb_points if point not in points_to_subtract
            ]
            # rgb_points_exclude_blobs = set(rgb_points) - set(rgb_points_subtract)
            # rgb_points_exclude_blobs = list(rgb_points_exclude_blobs)

            for point in rgb_points_exclude_blobs:
                rgb_test_img = cv2.circle(img=rgb_test_img, center=(int(1000), point), radius=2, color=(0, 255, 0), thickness=-1)

            # plt.imshow(rgb_test_img)



            ## gradient와 rgb 밝기에서 얻어진 모든 커피 수면 후보를 합치는 코드
            # 중복을 추적할 세트 생성
            union_set = set()
            # 첫 번째 리스트의 요소를 먼저 추가
            result = []
            for item in inflection_points_exclude_blobs:
                if item not in union_set:
                    result.append(item)
                    union_set.add(item)

            # 두 번째 리스트의 요소를 순서대로 확인하며 중복이 아니면 추가
            for item in rgb_points_exclude_blobs:
                if item not in union_set:
                    result.append(item)
                    union_set.add(item)

            union_points = list(union_set)
            union_points.sort() ## 오름차순으로 정렬

            union_img = cv2.imread(img_path)
            for i in union_points:
                if i > 1040 and i < 1400:
                    union_img = cv2.circle(img=union_img, center=(int(1000), i), radius=2, color=(255, 0, 0), thickness=-1)

            # plt.imshow(union_img)   



            


            ## 최종 합쳐진 데이터에서 마지막 필터링 로직을 시전.
            union_inflection_points = {}
            for i in union_points: ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
                print([i, all_inflection_points_with_val[i]])
                union_inflection_points[i] = all_inflection_points_with_val[i]


            meaningful_inflection_points = []
            meaningful_inflection_points_grad_val = {}

            for idx, grad_val in union_inflection_points.items():


                if coffee_type == 'iced': 
                    
                    if idx > 1250:
                        continue

                    # if rgb_img[idx, 1000].mean() > 115 and rgb_img[idx, 1000].mean() < 35:
                    #     continue
                            
                        
                    # if p_point == 'p13':
                    if idx < 1400 and idx > 1060: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
                        if grad_val >= 10: ##60 ## 10 for iced americano
                            # if float(rgb_img[idx:idx+10, int(1000)-10:int(1000)+10].mean()) < 90:
                    
                            meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135
                            meaningful_inflection_points_grad_val[idx] = grad_val
                            # elif float(rgb_img[idx:idx+10, int(1000)-10:int(1000)+10].mean()) < 150:


                elif coffee_type == 'hot':

                    # if p_point == 'p13':
                    if idx < 1400 and idx > 1060: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                    # if idx < 1500 and idx > 1400: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
                        if grad_val >= 110: ##60 ## 10 for iced americano
                        
                            meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135





            ## 커피컵 아래부분과 윗부분 탐지
            cup_top_bottom = []
            # for idx, grad_val in inflection_points_with_val.items():
            for idx, grad_val in all_inflection_points_with_val.items():                
                # print(idx)
                if grad_val > 130 and idx < 1440 and idx > 985: ## 130   
                    """
                    현재 부스에서 커피컵 가장 위쪽은 픽셀위치 1000이 넘지 않기 때문에 idx > 999로 설정하였다. 다른 부스에서 값이 많이 달라지는지 확인하여야 한다.
                    
                    """
                    cup_top_bottom.append(idx)
                    cup_top_bottom[0] ##cup bottom
                    cup_top_bottom[-1] ##cup top


            ## meaningful_inflection_points[0]이 커피 수면 1순위 후보
            imggg = cv2.imread(img_path)
            imggg = cv2.circle(img=imggg, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
            imggg = cv2.circle(img=imggg, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
            # img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
            imggg = cv2.circle(img=imggg, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
            # img_ROI = cv2.circle(img=im, center=(int(1000), final_pick+1), radius=5, color=(0, 255, 0), thickness=-1)
            # plt.imshow(imggg)
            



            filename = img_path.split('/')[-1]#.strip('.jpg')
            os.makedirs(f'{result_dir}/rgb_test', exist_ok=True)
            os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
            os.makedirs(f'{result_dir}/coffee_blob', exist_ok=True)
            if imggg is not None:
                cv2.imwrite(f'{result_dir}/grad_filter/{filename}', imggg)
            if union_img is not None:
                cv2.imwrite(f'{result_dir}/rgb_test/{filename}', union_img)
            if im_with_keypoints is not None:
                cv2.imwrite(f'{result_dir}/coffee_blob/{filename}', im_with_keypoints)
            
            img_path = None 

        except Exception as e:
            # traceback.print_exc()
            # traceback.format_exc()
            # tb = traceback.extract_tb(sys.exc_info()[2])[-1]  # traceback 객체 추출
            # # last_call = tb[-1]  # 가장 마지막 에러 위치
            # print(f"[에러] {e} (파일: {tb.filename}, 함수: {tb.name}, 줄: {tb.lineno})")
            # logger.info(f"[에러] {e} (파일: {tb.filename}, 함수: {tb.name}, 줄: {tb.lineno})")
            # traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
            tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
            print(f"에러 발생:\n{tb_str}")
            logger.info(tb_str)
            raise e
            
            # continue



# ##p13 최소 1089



#             # # continue

#             # test_img = cv2.imread(img_path)
#             # # # test_img = cv2.circle(img=test_img, center=(int(1000), 1200), radius=5, color=(0, 255, 0), thickness=-1)
#             # # # test_img = cv2.circle(img=test_img, center=(int(1000), 1350), radius=5, color=(0, 255, 0), thickness=-1)
#             # # # test_img = cv2.circle(img=test_img, center=(int(1000), 1450), radius=5, color=(255, 0, 0), thickness=-1)
#             # # # test_img = cv2.circle(img=test_img, center=(int(1000), 1500), radius=5, color=(255, 0, 0), thickness=-1)
#             # test_img = cv2.circle(img=test_img, center=(int(1000), 1123), radius=5, color=(0, 255, 0), thickness=-1)
            
#             # plt.imshow(test_img)            

#             # # test_img[1200:1250, 950:1050].mean()
#             # # test_img[1330:1370, 950:1050].mean()
#             # # test_img[1300:1350, 950:1050].mean()
            
#             # # test_img[1430:1470, 950:1050].mean()
#             # # test_img[1480:1520, 950:1050].mean()

            



#             # meaningful_inflection_points = []
#             # meaningful_inflection_points_grad_val = {}

#             # for idx, grad_val in inflection_points_with_val.items():


#             #     if coffee_type == 'iced': 
                    
#             #         if idx > 1250:
#             #             continue

#             #         if rgb_img[idx, 1000].mean() > 115 and rgb_img[idx, 1000].mean() < 35:
#             #             continue
                         
                        
#             #         # if p_point == 'p13':
#             #         if idx < 1180 and idx > 1090: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
#             #             if grad_val >= 110: ##60 ## 10 for iced americano
#             #                 # if float(rgb_img[idx:idx+10, int(1000)-10:int(1000)+10].mean()) < 90:
                    
#             #                 meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135
#             #                 meaningful_inflection_points_grad_val[idx] = grad_val
#             #                 # elif float(rgb_img[idx:idx+10, int(1000)-10:int(1000)+10].mean()) < 150:


#             #     elif coffee_type == 'hot':

#             #         # if p_point == 'p13':
#             #         if idx < 1195 and idx > 1138: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
#             #         # if idx < 1500 and idx > 1400: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
#             #             if grad_val >= 110: ##60 ## 10 for iced americano
                        
#             #                 meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135




#             # for i in meaningful_inflection_points:
#             #     print([i,float(rgb_img[i:i+10, int(1000)-10:int(1000)+10].mean())])

#             # im = cv2.imread(img_path)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1166), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), final_pick+1), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)




#             # ## meaningful_inflection_points를 이미지에 그려서 확인해보기
#             # im = cv2.imread(img_path)
#             # for point in meaningful_inflection_points:
#             #     im = cv2.circle(img=im, center=(int(1000), 1156), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)
#             # plt.imshow(img_ROI)

#             # i = 1120
#             # # # float(rgb_img[i:i+10, int(1000)-10:int(1000)+10].mean())
#             # # float(rgb_img[i-10:i, int(1000)-10:int(1000)+10].mean())

#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), i), radius=3, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[max_change_idx+1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000)-10, i), radius=3, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000)+10, i), radius=3, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000)-10, i +10), radius=3, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000)+10, i +10), radius=3, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)


#             # val = float(img_ROI[1120-20:1120+20, int(1000)-10:int(1000)+10].mean())

#             test_list = []
#             test_dict = {}
#             rgb_val_list = []
#             rgb_idx_list = []
#             twopoints_gap_list = []
#             twopoints_gap_x_list = []
#             twopoints_gap_y_list = []
#             filtered_rgb_val_list = [] 
#             filterd_rgb_idx_list = []



#             ## meaningful_inflection_points의 인덱스 숫자가 클수록 이미지 아래쪽이다.
#             ## 주변 RGB값을 평균내서 체크하기 
#             # for i in meaningful_inflection_points:
#             #     print(i)
#             #     val = float(rgb_img[i:i+2, int(1000)-60:int(1000)+60].mean())
#             #     test_list.append([i, val])
#             #     test_dict[i] = val
#             #     rgb_val_list.append(val)
#             #     rgb_idx_list.append(i)


#             for i in meaningful_inflection_points:
#                 print(i)
#                 val = float(rgb_img[i, int(1000)].mean())
#                 test_list.append([i, val])
#                 test_dict[i] = val
#                 rgb_val_list.append(val)
#                 rgb_idx_list.append(i)



#             # test_img = cv2.imread(img_path)
#             # test_img = cv2.circle(img=test_img, center=(int(1000), 1138), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(test_img)            


            
#             # rgb 변화량 계산 (연속된 차이)
#             diffs = np.abs(np.diff(rgb_val_list))
#             # 변화량 절대값이 가장 큰 인덱스 찾기
#             max_change_idx = int(np.argmax(np.abs(diffs)))
#             rgb_idx_list[max_change_idx]
#             # 변화량 절대값이 가장 큰 순서로 인덱스 찾기
#             sorted_indices = np.argsort(-diffs)  # 음수(-) 붙이면 내림차순
#             rgb_idx_list[sorted_indices[0]]
            


#             # rgb_idx_list[7]
#             # rgb_idx_list[7-1]
#             # rgb_idx_list[7+1]

#             # rgb_val_list[rgb_idx_list[7+1]]
#             # rgb_idx_list[12]
#             # rgb_idx_list[11]

#             ## 1080 ~ 1180사이값만 확인
#             ## RGB 값의 변화량이 높은 인덱스들의  확인
#             idx_diffs = np.abs(np.diff(rgb_idx_list))
#             idx_sorted_indices = np.argsort(-idx_diffs)
#             rgb_idx_list[idx_sorted_indices[0]]
#             rgb_idx_list[idx_sorted_indices[0]+1]


#             im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[idx_sorted_indices[0]]), radius=4, color=(0, 255, 0), thickness=-1)
#             img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[idx_sorted_indices[0]+1]), radius=4, color=(0, 0, 255), thickness=-1)
#             # plt.imshow(im)


#             # # 3보다 작은 숫자 제거
#             # filtered = idx_diffs[idx_diffs >= 3 ] 



#             # # len(rgb_idx_list[:-1])
#             # ## 변화량이 가장 컷던 topn개를 선택 (2개)
#             # # topn = [rgb_idx_list[i+1] for i in idx_sorted_indices[:2] if rgb_idx_list[i] is not None]
#             # topn = [int(i) for i in sorted_indices[:2] if rgb_idx_list[i] is not None]
#             # # rgb_idx_list[7+1]
#             #     # vals = [
#             #     #     test_dict[rgb_idx_list[7]],
#             #     #     test_dict[rgb_idx_list[7 - 1]],
#             #     #     test_dict[rgb_idx_list[7 + 1]]
#             #     # ]

#             # idx = min(topn)
#             # # idx =7
#             # vals = [
#             #     test_dict[rgb_idx_list[idx]],
#             #     test_dict[rgb_idx_list[idx - 1]],
#             #     test_dict[rgb_idx_list[idx + 1]]
#             # ]
            
#             # print(vals)

#             # min_val = min(vals)
#             # # 최소값의 index (0, 1, 2 중 하나)
#             # min_idx_local = vals.index(min_val)



#             # print(min_val, min_idx_local)

#             # if min_idx_local == 0:
#             #     print(0)
#             #     ff = rgb_idx_list[idx]
#             # elif min_idx_local == 1:
#             #     print(1)
#             #     ff = rgb_idx_list[idx - 1]
#             # elif min_idx_local == 2:
#             #     print(2)
#             #     ff = rgb_idx_list[idx + 1]



#             # im = cv2.imread(img_path)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[idx]), radius=4, color=(255, 0, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[idx - 1]), radius=4, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[idx + 1]), radius=4, color=(0, 0, 255), thickness=-1)
#             # # plt.imshow(im)


#             #     global_min_idx = int(np.where(np.array(rgb_val_list) == min_val)[0])
#             #     ff = rgb_idx_list[global_min_idx]
#             #     rgb_val_list


#             # # meaningful_inflection_points를 이미지에 그려서 확인해보기
#             # im = cv2.imread(img_path)
#             # im = cv2.circle(img=im, center=(int(1000), 1146), radius=2, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)







#             # ## 그중 RGB값이 낮은 값을 선택 
#             # filtered_rgb = [rgb_value for idx, rgb_value in test_dict.items() if idx in topn]


#             # # filtered_rgb = [(idx, rgb_value) for idx, rgb_value in test_dict.items() if idx in topn]
#             # # check_rgb_diff_from_max = [rgb_v for rgb_v in filtered_rgb if rgb_v < max(filtered_rgb)*0.97]
#             # check_rgb_diff_from_max = [rgb_v if rgb_v < max(filtered_rgb) * 0.91 else False for rgb_v in filtered_rgb]
#             # # check_rgb_diff_from_max = [rgb_v if rgb_v < max(filtered_rgb) * 0.97 else False for rgb_v in filtered_rgb]
            

#             # if np.array(check_rgb_diff_from_max).all() == True:
#             #     # min(topn)
#             #     final_pick = topn[0]
#             # else:
#             #     last_indices = []
#             #     for i, rgb_ in enumerate(check_rgb_diff_from_max):
#             #         if rgb_ != False:
#             #             print(topn[i])
#             #             last_indices.append(topn[i])
#             #     final_pick = min(last_indices)

#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), 1136), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), final_pick), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), final_pick+1), radius=5, color=(0, 255, 0), thickness=-1)
#             # # plt.imshow(im)

                


                
#             # min(rgb_val_list)
#             # max(rgb_idx_list)

#             # for j, value in enumerate(rgb_val_list):
#             #     if value < max(rgb_val_list)*0.88:
#             #         filterd_rgb_idx_list.append(rgb_idx_list[j])
#             #         filtered_rgb_val_list.append(value)
        


#             # for i, (x, y) in enumerate(zip(filterd_rgb_idx_list[:-1], filterd_rgb_idx_list[1:])):
#             #     # twopoints_gap_list.append([x, y ,x-y])
#             #     twopoints_gap_list.append(x-y)
#             #     twopoints_gap_x_list.append(x)
#             #     twopoints_gap_y_list.append(y)
#             # final_inflection_points_argmax = twopoints_gap_list.index(max(twopoints_gap_list))
#             # final_idx = rgb_idx_list[final_inflection_points_argmax]





#             # im = cv2.imread(img_path)
#             # # img_ROI = cv2.rectangle(im, (1000-20, 1126,), (1000+20, 1126+30), (0, 255, 0), 2)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1148), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[max_change_idx+1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000)-30, 1103 -20), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000)+30, 1103 -20), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000)-30, 1103 +20), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000)+30, 1103 +20), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)
                


#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), 1136), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[max_change_idx]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), rgb_idx_list[max_change_idx+1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)
#             # logger.info(f"Type: {coffee_type}, Location: {p_point}, final_idx: {final_idx}, Filename: {filename}")
                
#             filename = img_path.split('/')[-1]#.strip('.jpg')
#             os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
#             cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
#             # nowtime = datetime.now()
#             # logger.info(f"Timestamp: {nowtime}, Type: {coffee_type}, Location: {p_point}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
#             # logger.info(f"Type: {coffee_type}, Location: {p_point}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
            
#             """
#             여기에다가 이제 픽셀갯수를 센 것을 거리로 환산한다.
#             """
#             num_of_pixel = meaningful_inflection_points[-1] - cup_top_bottom[-1]
#             mm_per_pixel = 0.208705357 ##p15에서의             
#             print('='*64)
#             print(f'Number of pixel: {num_of_pixel}')
#             print('='*64)
#             print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
#             print('='*64)
#             final_distance = round(mm_per_pixel*num_of_pixel, 3)
#             print(f'Final distance: {final_distance}mm')
#             finish_time = time.time()
#             print('='*64)
#             print(f'time taken: {finish_time - start_time} seconds')
#             nowtime = datetime.now()
#             # print(nowtime)
#             # now_strf = now_datetime.strftime("%Y%m%d-%H%M%S")
#             # logger.info(f"Distance: {final_distance} mm, Type: {coffee_type}, Location: {p_point}, Mask: {mask_path.split('/')[-1]}")
        



#             # final_inflection_points = []
#             # final_inflection_points_index = []
#             # if coffee_type == 'iced': 
#             #     for i, (x, y) in enumerate(zip(meaningful_inflection_points[:-1], meaningful_inflection_points[1:])):
#             #         if x-y >= 5:
#             #             print(x, y)
#             #             final_inflection_points.append(x - y)
#             #             final_inflection_points_index.append(y)
#             #             # max(final_inflection_points)
#             #             final_inflection_points_argmax = final_inflection_points.index(max(final_inflection_points))
#             #             final_idx = final_inflection_points_index[final_inflection_points_argmax]

#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), final_idx), radius=5, color=(0, 255, 0), thickness=-1)



#             # val_list = []
#             # for i in meaningful_inflection_points:
#             #     val = float(img_ROI[i:i+30, 970:1030].mean())
#             #     val_list.append([i,val])


#             # float(img_ROI[1169:1199, 970:1030].mean())
#             # float(img_ROI[1113:1143, 970:1030].mean())
#             # float(img_ROI[1115:1115+30, 970:1030].mean())

#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1137), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(img_ROI)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1189), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(970, 1199), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(1030, 1199), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(970, 1159), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(1030, 1159), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(1000, 1113), radius=1, color=(0, 255, 0), thickness=-1)

#             # im = cv2.imread(img_path)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1120), radius=5, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(im)

#             # if coffee_type == 'iced': 
#             #     for i, (x, y) in enumerate(zip(meaningful_inflection_points[:-1], meaningful_inflection_points[1:])):
#             #         if x-y > 8:
#             #             print(x, y)
#             #             final_inflection_points.append(x)



#             # im = cv2.imread(img_path)
#             # img_ROI = cv2.circle(img=im, center=(int(1000), 1137), radius=7, color=(0, 255, 0), thickness=-1)
#             # plt.imshow(img_ROI)

        
#             # # im = cv2.imread(img_path)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#             # # plt.imshow(img_ROI)
#             # filename = img_path.split('/')[-1]#.strip('.jpg')
#             # os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
#             # cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
#             # # nowtime = datetime.now()
#             # # logger.info(f"Timestamp: {nowtime}, Type: {coffee_type}, Location: {p_point}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
#             # # logger.info(f"Type: {coffee_type}, Location: {p_point}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
            
#             # """
#             # 여기에다가 이제 픽셀갯수를 센 것을 거리로 환산한다.
#             # """
#             # num_of_pixel = meaningful_inflection_points[-1] - cup_top_bottom[-1]
#             # mm_per_pixel = 0.208705357 ##p15에서의             
#             # print('='*64)
#             # print(f'Number of pixel: {num_of_pixel}')
#             # print('='*64)
#             # print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
#             # print('='*64)
#             # final_distance = round(mm_per_pixel*num_of_pixel, 3)
#             # print(f'Final distance: {final_distance}mm')
#             # finish_time = time.time()
#             # print('='*64)
#             # print(f'time taken: {finish_time - start_time} seconds')
#             # nowtime = datetime.now()
#             # # print(nowtime)
#             # # now_strf = now_datetime.strftime("%Y%m%d-%H%M%S")
#             # logger.info(f"Distance: {final_distance} mm, Type: {coffee_type}, Location: {p_point}, Mask: {mask_path.split('/')[-1]}")
        

#         except Exception as e:
#             # traceback.print_exc()
#             # traceback.format_exc()
#             # tb = traceback.extract_tb(sys.exc_info()[2])[-1]  # traceback 객체 추출
#             # # last_call = tb[-1]  # 가장 마지막 에러 위치
#             # print(f"[에러] {e} (파일: {tb.filename}, 함수: {tb.name}, 줄: {tb.lineno})")
#             # logger.info(f"[에러] {e} (파일: {tb.filename}, 함수: {tb.name}, 줄: {tb.lineno})")
#             # traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
#             tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
#             print(f"🔥 에러 발생:\n{tb_str}")
#             logger.info(tb_str)
#             raise e  # 에러를 다시 발생시켜서 프로그램을 중단시키고, 에러 로그를 남김
#             # continue



#         # #######################작은 노이즈 제외하는 테스트 ###########################
#         # threshold = 100
#         # min_consecutive = 5  # 최소 연속된 픽셀 수
#         # smoothed_grad = np.convolve(grad_list, np.ones(min_consecutive)/min_consecutive, mode='same')  # 윈도우 크기 5
#         # # threshold 이상인 부분의 y좌표 찾기 (지속적으로 높은 영역만)
        
        

#         # valid_regions = []
#         # current_region = []

#         # for i in range(len(smoothed_grad)):
#         #     if smoothed_grad[i] > threshold:
#         #         current_region.append(i)
#         #     else:
#         #         if len(current_region) >= min_consecutive:
#         #             valid_regions.append(current_region)
#         #         current_region = []

#         # # 마지막 남은 region도 추가
#         # if len(current_region) >= min_consecutive:
#         #     valid_regions.append(current_region)

#         # # 가장 아래쪽 (y 값이 가장 큰) 유효한 구간 선택
#         # if valid_regions:
#         #     bottom_region = max(valid_regions, key=lambda x: x[-1])  # y값이 가장 큰 구간
#         #     surface_y = inflection_points[bottom_region[-1]]  # y좌표 매핑
#         #     print(f"Selected surface y: {surface_y}")

#         #     # 이미지에 표시
#         #     im = cv2.imread(img_path)
#         #     img_ROI = cv2.circle(im, center=(int(1000), surface_y), radius=5, color=(255, 0, 0), thickness=-1)
#         #     plt.imshow(img_ROI)
#         #     filename = img_path.split('/')[-1]#.strip('.jpg')
#         #     cv2.imwrite(f'{result_dir}/grad_filter/{filename}', img_ROI)
#         # else:
#         #     print("No valid surface line detected.")

#         #######################작은 노이즈 제외하는 테스트 ###########################

#         #     # previous_inflection_point_distance = {}
#         #     for i, (x, y) in enumerate(zip(inflection_points[:-1], inflection_points[1:])):
#         #         # if meaningful_inflection_points[0] - x > 150: ##200
#         #         print(f"x: {x}, y: {y}")
#         #         next_inflection_point_distance[x] = x - y
#         #         # previous_inflection_point_distance[x] = inflection_points[:-1][i-1] - x

#         #         # print(f"{y}: {inflection_points_with_val[y]}")
#         #         if p_point == 'p13':
                    
#         #             if x < 1195 and x > 1100: ##p15 iced americano
                
#         #                 if x - y >= 10: ##60 ## 10 for iced americano
                        
#         #                     meaningful_inflection_points.append(x) ##y좌표  p15 iced = 1135            
                    
#         #         elif p_point == 'p15':
#         #             if x < 1195 and x > 1100: ##p15 iced americano
                        
#         #                 if x - y >= 10: ##60 ## 10 for iced americano
                        
#         #                     meaningful_inflection_points.append(x) ##y좌표  p15 iced = 1135

#         #         else:
#         #             meaningful_inflection_points.append(999) ##만약 제대로 안잡혔으면 그냥, 손님한테 제공할수 있도록 임의의 큰 숫자를 준다.

#         #             im = cv2.imread(img_path)
#         #             ##Grad mean filtering
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), 1107), radius=5, color=(0, 255, 0), thickness=-1)
#         #             plt.imshow(img_ROI)

            
                
#         #     if len(meaningful_inflection_points) != 1:
#         #         print(f"Length: {len(meaningful_inflection_points)}")
#         #         if coffee_type == 'iced':
#         #             ##############################
#         #             im = cv2.imread(img_path)
#         #             ##Grad mean filtering
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             filename = img_path.split('/')[-1]#.strip('.jpg')
#         #             os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
#         #             cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
#         #             print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
#         #             plt.imshow(img_ROI)
#         #         elif coffee_type == 'hot':
#         #             im = cv2.imread(img_path)
#         #             ##Grad mean filtering
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#         #             filename = img_path.split('/')[-1]#.strip('.jpg')
#         #             os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
#         #             cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
#         #             print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
#         #             plt.imshow(img_ROI)


#         #     elif len(meaningful_inflection_points) == 1:
#         #         print(f"Length: {len(meaningful_inflection_points)}")

#         #         ##############################
#         #         im = cv2.imread(img_path)
#         #         ##Grad mean filtering
#         #         img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
#         #         img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)
#         #         img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
#         #         filename = img_path.split('/')[-1]#.strip('.jpg')
#         #         os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
#         #         cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)
#         #         print(f"Grad mean filtering method saved at {result_dir}/grad_filter/{filename}")
#         #         plt.imshow(img_ROI)

            
#         #     else:
#         #         print('Meaningful result was not detected.')


#         #     """
#         #     여기에다가 이제 픽셀갯수를 센 것을 거리로 환산한다.
#         #     """
#         #     num_of_pixel = meaningful_inflection_points[0] - cup_top_bottom[-1]
#         #     mm_per_pixel = 0.21551724137931033 ##fixed            
#         #     print('='*64)
#         #     print(f'Number of pixel: {num_of_pixel}')
#         #     print('='*64)
#         #     print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
#         #     print('='*64)
#         #     print(f'Final distance: {0.21551724137931033*num_of_pixel}mm')
#         #     finish_time = time.time()
#         #     print('='*64)
#         #     print(f'time taken: {finish_time - start_time} seconds')
#         #     nowtime = datetime.now()
#         #     # print(nowtime)
#         #     # now_strf = now_datetime.strftime("%Y%m%d-%H%M%S")
#         #     logger.info(f"Timestamp: {nowtime}, Distance: {0.21551724137931033*num_of_pixel} mm, Type: {coffee_type}, Location: {p_point}, Mask: {mask_path.split('/')[-1]}")
        
#         # except Exception as e:
#         #     print(f"[FATAL ERROR] Processing failed for {img_path}: {e}")
#         #     logger.info(f"[FATAL ERROR] Processing failed for {img_path}: {e}")
#         #     traceback.print_exc()




















