from fastapi import status
from app.utils.observer import Observer, TaskStatusSubject, TaskStatusObserver, Status
from app.core.logging import logger
## DB
from app.utils.database_util import ConfigDbClient
from app.utils.api_exception import APIException
from datetime import datetime
import time

import json
import uuid
import asyncio
import cv2
import numpy as np
import pickle
import traceback
from PIL import Image

from torchvision import transforms
from ultralytics import YOLO 

#result_dir_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/beat-cam-server/images"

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
        self.trained_model_weight_path = "/home/sdt/workspace/mlmv/liquid_amount/runs/pose/train11/weights/best.pt"
        self. model = YOLO(self.trained_model_weight_path)
        # model.to('cuda')
        self.model.to('cpu')
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),  
            # transforms.RandomCrop(224),   
            # transforms.RandomHorizontalFlip(p=0.5),  
            # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), 
            transforms.ToTensor(),  # Tensor 변환 (0~1 스케일)
            # transforms.Normalize(mean=[0.485, 0.456, 0.406],  ## ImageNet 평균/표준편차
            #                      std=[0.229, 0.224, 0.225])
            ])


    async def liquid_amount(self, device_id, data1, data2):
        ## data1 -> 1 = hot americano, 2 = iced americano
        ## data2 = ?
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
        print(f"[{start.strftime('%Y-%m-%d %H:%M:%S')}.{start.microsecond // 1000:03d}] quantityDetection start")

        # 소켓 연결
        reader, writer = await asyncio.open_connection('192.168.190.25', 65432)

        ## 1. 사진을 촬영한다
        start_time = time.time()
        writer.write(b"liquid")
        await writer.drain()
        data = await reader.read(100)
        print(f"파일명: {data.decode()}")

        end = datetime.now()
        print(f"[{end.strftime('%Y-%m-%d %H:%M:%S')}.{end.microsecond // 1000:03d}] quantityDetection end diff = {(end - start).total_seconds() * 1000}")

        try:
            beverage_trigger = int(data1)

            now = datetime.now()
            now = now.strftime('%Y%m%d_%H:%M:%S')
            
            image_path = f"/home/sdt/Workspaces/vm_win10/win-folder-share/beat-cam-server/images/{data.decode()}"
            img = await asyncio.to_thread(cv2.imread, image_path)
            resized_img = await asyncio.to_thread(lambda: self.transform(Image.fromarray(img)))
            ml_results = await asyncio.to_thread(lambda: self.model(resized_img, device='cpu'))

            for ml_result in ml_results:
                # boxes = ml_result.boxes  # Boxes object for bounding box outputs
                # masks = ml_result.masks  # Masks object for segmentation masks outputs
                keypoints = ml_result.keypoints  # Keypoints object for pose outputs
                # probs = ml_result.probs  # Probs object for classification outputs
                # obb = ml_result.obb  # Oriented boxes object for OBB outputs
                # result.show()  # display to screen
                #await asyncio.to_thread(ml_result.save(filename=f"{result_dir_path}/{image_path.split('/')[-1]}.jpg"))  # save to disk
                #numbering += 1
                # beverage_vertical_point = await asyncio.to_thread(recalc_to_origin, original_img=img, keypoints=keypoints)
                #beverage_vertical_point = await asyncio.to_thread(recalc_to_origin, original_img=img, keypoints=keypoints)
                final_distance = await asyncio.to_thread(distance_measure, original_img=img, result=ml_result, mm_per_pixel=0.20416727, start_time = start_time)
            


            # ## 커피컵 위쪽 점 구하는 로직 
            # all_inflection_points_with_val = {}
            # for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 높은 곳에서 낮은 곳 방향으로 for loop
            #     grad_val = float(edges[i, int(keypoints.xy[0][0][0]*3.2)]) ##int(keypoints.xy[0][0][0]*3.2) = 좌우방향으로 중간지점
            #     all_inflection_points_with_val[i] = grad_val
            # cup_top_bottom = []
            # for idx, grad_val in all_inflection_points_with_val.items():                
            #     # print(idx)
            #     if grad_val > 130 and idx < 1440 and idx > 985: ## 130   
            #         """
            #         현재 부스에서 커피컵 가장 위쪽은 픽셀위치 beverage_measuring_point이 넘지 않기 때문에 idx > 999로 설정하였다. 다른 부스에서 값이 많이 달라지는지 확인하여야 한다.
                    
            #         """
            #         cup_top_bottom.append(idx)
            #         cup_top_bottom[0] ##cup bottom
            #         cup_top_bottom[-1] ##cup top
            
            # num_of_pixel = beverage_vertical_point - int(boxes.data[0][1]) ## int(boxes.data[0][1]) = top of the coffee cup
        
            # # plt.imshow(img_ROI)
            # mm_per_pixel = 0.208705357  ##fixed
            # final_result = 0.208705357 * num_of_pixel
            # print('update mm_per_pixel ======================================0.208705357')
            # print('=' * 64)
            # print(f'Number of pixel: {num_of_pixel}')
            # print('=' * 64)
            # print(f'mm per pixel: {mm_per_pixel}mm')  ##mm_per_pixel -> 0.3287671232876712 mm
            # print('=' * 64)
            # print(f'Final distance: {final_result}mm')
            # finish_time = time.time()
            # print('=' * 64)
            # print(f'time taken: {finish_time - start_time} seconds')

            result["VALUES"] = final_distance
            result["DESCRIPTION"] = "정량 감지에 성공했습니다."

            # logger.info(
                # f"Type: {beverage_trigger}, Distance: {final_distance}, Predicted: {meaningful_inflection_points[-1]}, Filename: {filename}")
        except Exception as e:
            tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
            print(f"에러 발생:\n{tb_str} 정상으로 리턴")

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


def recalc_to_origin(original_img, keypoints):
    # resized_img = transform(Image.fromarray(img))
    # resized_img = torch.permute(resized_img, (1,2,0))
    # resized_img = resized_img.cpu().numpy() 
    # resized_img = (resized_img * 255).astype(np.uint8)
    # resized_img = np.ascontiguousarray(resized_img)
    beverage_surface_vertical_point = int(keypoints.xy[0][0][1]*2.4)
    img = cv2.circle(img=original_img, center=(int(keypoints.xy[0][0][0]*3.2), int(keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
                            thickness=-1) 
    cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/iced_americano_result_{now}.jpg', img)
    # cv2.imwrite(f"/home/sdt/Workspace/hojun/liquid_amount/Beverage-Surface-Prediction-8/inf_ori_size/{im_path.split('/')[-1]}.jpg", img)



def distance_measure(original_img, result, mm_per_pixel, start_time):
    # resized_img = transform(Image.fromarray(img))
    # resized_img = torch.permute(resized_img, (1,2,0))
    # resized_img = resized_img.cpu().numpy() 
    # resized_img = (resized_img * 255).astype(np.uint8)
    # resized_img = np.ascontiguousarray(resized_img)
    now = datetime.datetime.now()
    result_dir_date = now.strftime("%Y-%m-%d")    
    file_name = str(now).replace(" ", "_") + ".jpg" 
    #int(result.boxes.data[0][1]*2.4) ##int(result.boxes.data[0][1]) = top height of coffee cup
    #int(int(result.boxes.data[0][0]) +int(result.boxes.data[0][2] - result.boxes.data[0][0])//2)*3.2 ## center of coffee cup

    ## top of coffee cup (height) and center of coffee cup (width)
    img = cv2.circle(img=original_img, center=(int((result.boxes.data[0][0] + result.boxes.data[0][2] - result.boxes.data[0][0]//2)*3.2), 
                    int(result.boxes.data[0][1]*2.4)), radius=5, color=(0, 255, 0),
                    thickness=-1) 
    ## coffee surface
    img = cv2.circle(img=original_img, center=(int(result.keypoints.xy[0][0][0]*3.2), int(result.keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
                            thickness=-1) 

    cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/{result_dir_date}/{file_name}', img)
    # cv2.imwrite(f"/home/sdt/Workspace/hojun/liquid_amount/Beverage-Surface-Prediction-8/inf_ori_size/{im_path.split('/')[-1]}.jpg", img)
    

    num_of_pixel = int(result.keypoints.xy[0][0][1]*2.4) - int(result.boxes.data[0][1]*2.4) ## beverage surface - top of coffee cup = difference height in No. of pixel
    # mm_per_pixel = 0.20416727 ##(p15+p13)/2에서의             
    print('='*64)
    print(f'Number of pixel: {num_of_pixel}')
    print('='*64)
    print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
    print('='*64)
    final_distance = round(mm_per_pixel*num_of_pixel, 3)
    print(f'Final distance: {final_distance}mm')
    print('='*64)
    finish_time = time.time()
    print(f'time taken: {finish_time - start_time} seconds')
    #nowtime = datetime.now()
    return final_distance