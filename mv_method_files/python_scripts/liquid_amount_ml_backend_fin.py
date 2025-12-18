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
import os
from torchvision import transforms
from ultralytics import YOLO 

class NoDetectionError(Exception):
    """이미지에서 객체가 감지되지 않았을 때 발생시키는 예외"""
    pass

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
        self.trained_model_weight_path = "/home/sdt/workspace/mlmv/liquid_amount/files_to_send/runs/pose/train4/weights/best.pt"
        self. model = YOLO(self.trained_model_weight_path)
        # model.to('cuda')
        self.model.to('cpu')
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),  
            transforms.ToTensor(),  # Tensor 변환 (0~1 스케일)
            ])


    async def liquid_amount(self, device_id, data1, data2):
        ## data1 -> 1 = hot americano, 2 = iced americano
        ## data2 = ?
        ## API 상태 조회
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
        logger.info(f"liquid_amount_target_image: {data.decode()}")

        end = datetime.now()
        logger.info(f"[{end.strftime('%Y-%m-%d %H:%M:%S')}.{end.microsecond // 1000:03d}] liquid amount camera capture time = {(end - start).total_seconds() * 1000}")

        try:
            beverage_trigger = int(data1)
            image_path = f"/home/sdt/Workspaces/vm_win10/win-folder-share/beat-cam-server/images/{data.decode()}"
            img = await asyncio.to_thread(cv2.imread, image_path)
            resized_img = await asyncio.to_thread(lambda: self.transform(Image.fromarray(img)))
            ml_results = await asyncio.to_thread(lambda: self.model(resized_img, device='cpu'))
            
            for ml_result in ml_results:
                if len(ml_result.boxes.data) == 0:
                    # 감지가 안 된 상황 → 에러 발생
                    raise NoDetectionError("객체가 감지되지 않았습니다.")
                else:
                    final_distance = await asyncio.to_thread(self.distance_measure, original_img=img, result=ml_result, mm_per_pixel=0.20416727, start_time = start_time, file_name_origin = data.decode())

            result["VALUES"] = final_distance
            result["DESCRIPTION"] = "정량 감지에 성공했습니다."
            end_time = time.time()

            logger.info(f"[*] liquid_amount result: Type: {beverage_trigger}, Distance: {final_distance}, time: {end_time - start_time},Filename: {data.decode()}")
        except Exception as e:
            tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
            logger.error(f"에러 발생:\n{tb_str} 정상으로 리턴")

            result = {
                "DEVICE_ID": device_id,
                "RESULT_CODE": "2000",
                "DESCRIPTION": f"에러 발생: {e}",
                "VALUES": "20"
            }
            return result
        except NoDetectionError as e:
            logger.error(f"[Error] liquid_amount 이미지에서 음료 감지 실패")
            result = {
                "DEVICE_ID": device_id,
                "RESULT_CODE": "2000",
                "DESCRIPTION": f"음료 감지 실패 에러 발생",
                "VALUES": "20"
            }
            return result
        finally:
            self.isBusy = False

        self.isBusy = False
        return result
    def distance_measure(self, original_img, result, mm_per_pixel, start_time, file_name_origin):
        # now = datetime.now()
        date_folder = file_name_origin.split(" ")[0]
        result_dir_path = f'/home/sdt/workspace/mlmv/liquid_amount/result/{date_folder}'  
        # result_dir_path = f'/home/sdt/workspace/mlmv/liquid_amount/result/{now.strftime("%Y-%m-%d")}'  
        os.makedirs(result_dir_path, exist_ok = True)
        # file_name = str(now).replace(" ", "_") + ".jpg" 
        ## top of coffee cup (height) and center of coffee cup (width)
        x1, y1, x2, y2 = result.boxes.data[0][:4]
        x1, y1, x2, y2 = map(int, [x1*3.2, y1*2.4, x2*3.2, y2*2.4])
        bbox_center = (int(x1 + (x2 - x1)//2),y1)
        img = cv2.circle(img=original_img, center=bbox_center, radius=5, color=(0, 255, 0),
                        thickness=-1) 

        # 박스 그리기
        img = cv2.rectangle(
            original_img,
            (x1, y1),
            (x2, y2),
            color=(0, 255, 0),   # 초록색
            thickness=1
        )
        # final_distance 계산
        num_of_pixel = int(result.keypoints.xy[0][0][1]*2.4) - int(result.boxes.data[0][1]*2.4) ## beverage surface - top of coffee cup = difference height in No. of pixel
        final_distance = round(mm_per_pixel*num_of_pixel, 3)

        # 이미지에 final_distance 텍스트 넣기 ---
        text = f"{final_distance:.2f}mm"    # mm 단위 포함 (원하면 제거 가능)
        text_pos = (x1, y1 - 10)            # bbox 왼쪽 위 살짝 위로

        cv2.putText(
            img,
            text,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,               # 글자 크기
            (0, 255, 0),       # 초록색
            2,                 # 두께
            cv2.LINE_AA
        )

        ## coffee surface
        img = cv2.circle(img=original_img, center=(int(result.keypoints.xy[0][0][0]*3.2), int(result.keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
                                thickness=-1) 
        cv2.imwrite(f'{result_dir_path}/{file_name_origin.replace(" ", "_")}', img)

        return final_distance
    
