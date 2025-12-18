from fastapi import status
from app.utils.observer import Observer, TaskStatusSubject, TaskStatusObserver, Status
from app.core.logging import logger
## DB
from app.utils.database_util import ConfigDbClient
from app.utils.api_exception import APIException
from app.utils.mqtt_client import MQTTClient
from datetime import datetime
import time

import json
import uuid
import asyncio
import cv2
import numpy as np
import pickle
import traceback


mqtt_client = MQTTClient.get_instance()
## Fixed parameters
beverage_measuring_point = int(1000) ## x축방향으로 우리가 음료 정량 측정할 위치
blob_roi_left_loc = int(980)  ## 기준점을 중심으로 좌측 끝 커피블롭 체크하는 영역 위치 
blob_roi_right_loc = int(1020) ## 기준점을 중심으로 우측 끝 커피블롭 체크하는 영역 위치
w_buffer = int(8) ##x축으로 커피블롭이 발견되었을 때 실제 발견된 커피블롭에서 buffer만큼 더 블롭으로 간주하도록 하기 위함 
h_buffer = int(8) ##y축으로 커피블롭이 발견되었을 때 실제 발견된 커피블롭에서 buffer만큼 더 블롭으로 간주하도록 하기 위함
beverage_candidate_top = int(1100) ## 음료 수면 감지 후보 가장 윗부분. 이보다 더 윗 부분은 음료 수면일리 없다라는 가정. ##민감 
beverage_candidate_bottom = int(1400) ## 음료 수면 감지 후보 가장 아랫부분. 이보다 더 아랫 부분은 음료 수면일리 없다라는 가정.
beverage_blob_detect_top = int(700) ## 음료 자국 검출 시 가장 윗 부분. 이 이상은 필요없다.
beverage_blob_detect_bottom = int(1300) ## 음료 자국 검출 시 가장 아랫 부분. 이 이하는 필요없다.
beverage_gradient_value_threshold = 125.0 ## 음료 수면 후보를 추출하기 위한 그레디언트 임계치. 이 보다 작은 값이어야 음료 수면 후보일 것이다 라는 가정.
beverage_rgb_value_threshold = 108 ## 120 음료 수면 후보를 추출하기 위한 RGB값 임계치. 이 보다 작은 값이어야 음료 수면 후보일 것이다 라는 가정.
neighboring_pixel_length = 10 ## 좌우 양 옆으로 inflection point의 n개 픽셀씩 더 가져와 평균을 내기 위한 값
beverage_blob_screening_upper_part_bottom_threshold = 1120 ## 1100 ##민감
beverage_blob_screening_lower_part_top_threshold = 1190


params = cv2.SimpleBlobDetector_Params()
params.filterByArea = True
params.minArea = 1      ## 최소 크기 (작은 점 검출)
params.maxArea = 30    ## 최대 크기 (너무 큰 건 제외)
# Change thresholds
# params.minThreshold = 0
# params.maxThreshold = 160
params.filterByCircularity = False
params.filterByConvexity = False
params.filterByInertia = False
detector = cv2.SimpleBlobDetector_create(params)

class LiquidAmountFunc:

    def __init__(self):
        self.isBusy = False
        self.device_id = "0003"
        self.task_status_subject = TaskStatusSubject()
        self.observer = TaskStatusObserver()
        self.task_status_subject.register_observer(self.observer)
        self.task_status_subject.set_task_status(self.device_id, Status.IDLE)
        # DB
        self.configDB = ConfigDbClient()


    async def liquid_amount(self, device_id, data1, data2):
        ## API 상태 조회(Is busy?? not busy??)
        if self.isBusy == True:
            raise APIException(result_type="ERROR", error_code=430, msg="SYSTEM BUSY.")

        ## 변수 초기화
        self.isBusy = True
        result = {
            "DEVICE_ID": device_id,
            "RESULT_CODE": "2000",
            "DESCRIPTION": "",
            "VALUES": "null"
        }

        ## 1.Device 번호 체크
        if device_id != self.device_id:
            self.isBusy = False
            raise APIException(result_type="ERROR", error_code=status.HTTP_400_BAD_REQUEST, msg="Invalid device ID.")

        ## Setting
        start = datetime.now()
        print(f"[{start.strftime('%Y-%m-%d %H:%M:%S')}.{start.microsecond // 1000:03d}]🔗 quantityDetection start")

        # 소켓 연결
        reader, writer = await asyncio.open_connection('192.168.190.25', 65432)

        ## 1. 사진을 촬영한다
        writer.write(b"liquid")
        await writer.drain()
        data = await reader.read(100)
        print(f"파일명: {data.decode()}")

        end = datetime.now()
        print(f"[{end.strftime('%Y-%m-%d %H:%M:%S')}.{end.microsecond // 1000:03d}]🔗 quantityDetection end diff = {(end - start).total_seconds() * 1000}")



        edges = None
        th_edges = None
        i = None
        rgb_img = None
        blob_img = None 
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
        h = None
        w = None


        try:
            beverage_trigger = int(data1)

            now = datetime.now()
            now = now.strftime('%Y%m%d_%H:%M:%S')
            start_time = time.time()

            image_path = f"/home/sdt/Workspaces/vm_win10/win-folder-share/beat-cam-server/images/{data.decode()}"

            if beverage_trigger == 1:
                mask_path = "/home/sdt/workspace/mlmv/liquid_amount/masks/p15_mask_gripper_closed_loose.jpg"
            elif beverage_trigger == 2:
                mask_path = "/home/sdt/workspace/mlmv/liquid_amount/masks/p13_mask_gripper_closed_loose.jpg"

            img_ROI = await crop_ROI(image_path=image_path, mask_path=mask_path)
            original_image = cv2.imread(image_path)

            edges = await scharr_edge_detection(img_ROI)
            _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY)


            rgb_img = cv2.imread(img_path)
            blob_img = cv2.imread(img_path)

            blob_roi = blob_img[:, blob_roi_left_loc:blob_roi_right_loc]

            ## 키포인트(방울 위치) 검출
            keypoints = detector.detect(blob_roi)
            coffee_blobs = []

            ## keypoints (탐지된 튄 커피 블롭) + 근처 영역 버퍼를 포함한 튄 커피 영역 저장
            for kp in keypoints:
                x = int(kp.pt[0]) ##x축으로
                y = int(kp.pt[1]) ##y축으로 

                if beverage_blob_detect_bottom > y > beverage_blob_detect_top:
                    im_with_keypoints = cv2.circle(img=blob_img, center=(int(kp.pt[0]+blob_roi_left_loc), int(kp.pt[1])), radius=5, color=(0, 255, 0), thickness=2)
                    coffee_blobs.append([y-h_buffer, y+h_buffer, blob_roi_left_loc+x-w_buffer, blob_roi_left_loc+x+w_buffer]) ##h1,h,w1,w2 (in numpy)



            grad_list = []
            grad_dict = {}
            all_inflection_points_with_val = {}

            ## 전체 gradients 저장
            # for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
            for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
                grad_val = float(edges[i, beverage_measuring_point])
                all_inflection_points_with_val[i] = grad_val

            grad_img = cv2.imread(img_path)
            inflection_points = []
            inflection_points_subtract = []

            for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop

                grad_val = float(edges[i, beverage_measuring_point])
                grad_list.append(grad_val)

                ## 경험적으로  125보다 높은 gradient가 행 beverage_candidate_top ~ beverage_candidate_bottom 사이에 오는 경우 커피 수면이 잘 잡아지는 것을 확인
                if (grad_val > beverage_gradient_value_threshold) and (beverage_candidate_top < i < beverage_candidate_bottom) \
                    and (float(edges[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean()) < float(edges[i, beverage_measuring_point])) \
                    and (float(rgb_img[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean()+6)< float(rgb_img[i, beverage_measuring_point].mean())):## and rgb_img[i, beverage_measuring_point].mean() < 100:

                    print(f"idx: {i}, grad: {edges[i, beverage_measuring_point]}, ROI_grad: {float(edges[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean())}, RGB: {float(rgb_img[i, beverage_measuring_point].mean())}, ROI_RGB: {float(rgb_img[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean())}")
                    inflection_points.append(i)

                ## 만약 위 조건문으로 걸러지지 않으면, 하나의 조건을 완화해서 커피 수면 포인트 잡기 위한 데이터 수집을 한다. 
                elif (grad_val > beverage_gradient_value_threshold) and (beverage_candidate_top < i < beverage_candidate_bottom) \
                    and (float(edges[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean()) < float(edges[i, beverage_measuring_point])):
                    
                    print(f"idx: {i}, grad: {edges[i, beverage_measuring_point]}, ROI_grad: {float(edges[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean())}, RGB: {float(rgb_img[i, beverage_measuring_point].mean())}, ROI_RGB: {float(rgb_img[i-neighboring_pixel_length:i+neighboring_pixel_length, beverage_measuring_point].mean())}")
                   
                    inflection_points.append(i)

                ## 커피 블롭으로 잡힌것과 커피 수면 후보로 잡힌 지점들이 겹치는 부분이 있으면, 커피 블롭이라고 생각하고, 제외를 시킨다.
                for coffee_blob in coffee_blobs:   ##h1,h2,w1,w2 (in numpy)
                    if (coffee_blob[0]<= i <= coffee_blob[1]) and ((900 < i < beverage_blob_screening_upper_part_bottom_threshold) or (beverage_candidate_bottom > i > beverage_blob_screening_lower_part_top_threshold)):
                        inflection_points_subtract.append(i)

            ## inflection_points[0]는 커피 수면의 1순위 후보인데, 이 부분이 커피 블롭 부분에 있다면, 커피 블롭이 잘못하고 커피 수면을 제외시킬 수 있기 때문에, 이를 방지하도록 하고,
            if inflection_points[0] in inflection_points_subtract:
                print('Detected beverage blobs overlap with top candidate, which means it is not a blob but actually beverage surface. No exclusion applied.')
                inflection_points_exclude_blobs = inflection_points

            ## 그렇지 않으면, 커피 블롭 부분을 제외 시킨다.
            else:
                print('Detected beverage blobs overlap with top candidate. No exclusion applied.')
                for i in reversed(range(edges.shape[0])): 

                    # 속도 향상을 위해 inflections_subtract를 세트로 변환
                    points_to_subtract = set(inflection_points_subtract)
                    # 리스트 컴프리헨션으로 순서 유지하며 차집합 연산
                    inflection_points_exclude_blobs = [
                        point for point in inflection_points if point not in points_to_subtract
                    ]


            rgb_test_img = cv2.imread(img_path)
            rgb_list = [] 
            rgb_points_subtract = []
            rgb_points = []
            rgb_points_dict = {}

            for i in reversed(range(rgb_img.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop

                rgb_val = float(rgb_img[i, beverage_measuring_point].mean())
                ## 밝기로도 필터링을 추가해준다. 이유: 너무 밝으면 아마 흰 컵 부분일 것이기 때문에.
                if rgb_val < beverage_rgb_value_threshold and i > beverage_candidate_top and i < beverage_candidate_bottom: ## rgb_val < 135 --->밝기 135 이하면 아마 음료를 찾지 않을까 하는 생각.
                    rgb_list.append(rgb_val)
                    rgb_points.append(i)
                    for coffee_blob in coffee_blobs:   ##h1,h2,w1,w2 (in numpy)

                        if (coffee_blob[0]<= i <= coffee_blob[1]) and ((900 < i < beverage_blob_screening_upper_part_bottom_threshold) or (beverage_candidate_bottom > i > beverage_blob_screening_lower_part_top_threshold)):
                            inflection_points_subtract.append(i)

            # 속도 향상을 위해 inflections_subtract를 세트로 변환
            points_to_subtract = set(rgb_points_subtract)
            # 리스트 컴프리헨션으로 순서 유지하며 차집합 연산
            rgb_points_exclude_blobs = [
                point for point in rgb_points if point not in points_to_subtract
            ]


            union_set = set()
            ## 첫 번째 리스트의 요소를 먼저 추가
            result = []
            for item in inflection_points_exclude_blobs:
                if item not in union_set:
                    result.append(item)
                    union_set.add(item)

            ## 두 번째 리스트의 요소를 순서대로 확인하며 중복이 아니면 추가
            for item in rgb_points_exclude_blobs:
                if item not in union_set:
                    result.append(item)
                    union_set.add(item)

            union_points = list(union_set)
            union_points.sort() ## 오름차순으로 정렬



            ## 최종 합쳐진 데이터에서 마지막 필터링 로직을 시전.
            union_inflection_points = {}
            for i in union_points: ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
                union_inflection_points[i] = all_inflection_points_with_val[i]
            meaningful_inflection_points = []
            meaningful_inflection_points_grad_val = {}

            for idx, grad_val in union_inflection_points.items():

                if coffee_type == 'iced': 
                    
                    if idx > 1250:
                        continue

                    if idx < beverage_candidate_bottom and idx > beverage_candidate_top: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
                        if grad_val >= 10: ##60 ## 10 for iced americano
                            meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135
                            meaningful_inflection_points_grad_val[idx] = grad_val

                elif coffee_type == 'hot':

                    if idx < beverage_candidate_bottom and idx > beverage_candidate_top: ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        
                        if grad_val >= 110: ##60 ## 10 for iced americano
                            meaningful_inflection_points.append(idx) ##y좌표  p15 iced = 1135

            ## 커피컵 아래부분과 윗부분 탐지
            cup_top_bottom = []
            for idx, grad_val in all_inflection_points_with_val.items():                
                # print(idx)
                if grad_val > 130 and idx < 1440 and idx > 985: ## 130   
                    """
                    현재 부스에서 커피컵 가장 위쪽은 픽셀위치 beverage_measuring_point이 넘지 않기 때문에 idx > 999로 설정하였다. 다른 부스에서 값이 많이 달라지는지 확인하여야 한다.
                    
                    """
                    cup_top_bottom.append(idx)
                    cup_top_bottom[0] ##cup bottom
                    cup_top_bottom[-1] ##cup top


            ## meaningful_inflection_points[0]이 커피 수면 1순위 후보
            imggg = cv2.imread(img_path)
            imggg = cv2.circle(img=imggg, center=(beverage_measuring_point, cup_top_bottom[0]), radius=5, color=(0, 255, 0), thickness=-1)
            imggg = cv2.circle(img=imggg, center=(beverage_measuring_point, cup_top_bottom[-1]), radius=5, color=(0, 255, 0), thickness=-1)
            imggg = cv2.circle(img=imggg, center=(beverage_measuring_point, meaningful_inflection_points[0]), radius=5, color=(0, 255, 0), thickness=-1)


            filename = image_path.split('/')[-1]  # .strip('.jpg')
            if beverage_trigger == 1:  ##hot americano
                cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/hot_americano_result_{now}.jpg', imggg)

            elif beverage_trigger == 2:  ##iced americano
                cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/iced_americano_result_{now}.jpg', imggg)
            # os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
            # cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)

            num_of_pixel = meaningful_inflection_points[0] - cup_top_bottom[-1]

            mm_per_pixel = 0.208705357  ##fixed
            final_result = round(mm_per_pixel * num_of_pixel, 3)
            print('update mm_per_pixel ======================================0.208705357')
            print('=' * 64)
            print(f'Number of pixel: {num_of_pixel}')
            print('=' * 64)
            print(f'mm per pixel: {mm_per_pixel}mm')  ##mm_per_pixel -> 0.3287671232876712 mm
            print('=' * 64)
            print(f'Final distance: {final_result}mm')
            finish_time = time.time()
            print('=' * 64)
            print(f'time taken: {finish_time - start_time} seconds')

            result["VALUES"] = "20"
            result["DESCRIPTION"] = "정량 감지에 성공했습니다."

            logger.info(
                f"Type: {beverage_trigger}, Distance: {final_result}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
        except Exception as e:
            tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
            print(f"에러 발생:\n{tb_str} 정상으로 리턴")
            logger.info(tb_str)
            result = {
                "DEVICE_ID": device_id,
                "RESULT_CODE": "2000",
                "DESCRIPTION": "",
                "VALUES": "20"
            }
            return result
        finally:
            self.isBusy = False

        self.isBusy = False
        return result

async def crop_ROI(image_path, mask_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path)
    mask[mask > 1] = 1
    masked_image_ROI = image * mask
    return masked_image_ROI

async def scharr_edge_detection(image):
    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply Scharr operator to find the x and y gradients
    Gx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    Gy = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    # Compute the gradient magnitude
    gradient_magnitude = cv2.magnitude(Gx, Gy)
    return gradient_magnitude