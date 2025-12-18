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

            grad_list = []
            grad_dict = {}
            inflection_points_with_val = {}
            inflection_points = []

            for i in reversed(range(edges.shape[0])):  ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop

                # grad_val = th_edges[i, int((th_edges.shape[1]/2))]
                grad_val = float(edges[i, int(1000)])
                grad_list.append(grad_val)
                if grad_val > 70.0:
                    # print(f"{i, int((edges.shape[1] / 2))}, value: {grad_val}")
                    # n+=1
                    img_ROI[i:i + 4, int(edges.shape[1] / 2)] = (0, 0, 255)  ##빨간색으로 칠하기
                    # inflection_points_with_val.append((i, grad_val))
                    inflection_points_with_val[i] = grad_val
                    inflection_points.append(i)

            cup_top_bottom = []
            for idx, grad_val in inflection_points_with_val.items():
                # print(idx)
                if grad_val > 130 and idx < 1440 and idx > 1000:  ## for p15
                    """
                    현재 부스에서 커피컵 가장 위쪽은 픽셀위치 1000이 넘지 않기 때문에 idx > 999로 설정하였다. 다른 부스에서 값이 많이 달라지는지 확인하여야 한다.

                    """
                    cup_top_bottom.append(idx)
                    # cup_top_bottom[0] ##cup bottom
                    # cup_top_bottom[-1] ##cup top

            meaningful_inflection_points = []
            # final_inflection_points = []
            next_inflection_point_distance = {}

            for idx, grad_val in inflection_points_with_val.items():

                if beverage_trigger == 1:  ##hot americano

                    if idx < 1195 and idx > 1150:  ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        if grad_val >= 130:  ##60 ## 10 for iced americano
                            meaningful_inflection_points.append(idx)  ##y좌표  p15 iced = 1135

                elif beverage_trigger == 2:  ##iced americano

                    if idx < 1180 and idx > 1100:  ##아이스 아메리카노가 핫아메리카노 보다 양이 조금더 많은 것으로 보임
                        if grad_val >= 130:  ##60 ## 10 for iced americano
                            meaningful_inflection_points.append(idx)  ##y좌표  p15 iced = 1135

            im = cv2.imread(image_path)
            img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[0]), radius=5, color=(0, 255, 0),
                                 thickness=-1)
            img_ROI = cv2.circle(img=im, center=(int(1000), cup_top_bottom[-1]), radius=5, color=(0, 255, 0),
                                 thickness=-1)
            img_ROI = cv2.circle(img=im, center=(int(1000), meaningful_inflection_points[-1]), radius=5,
                                 color=(0, 255, 0), thickness=-1)
            # plt.imshow(img_ROI)

            filename = image_path.split('/')[-1]  # .strip('.jpg')
            if beverage_trigger == 1:  ##hot americano
                cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/hot_americano_result_{now}.jpg', im)

            elif beverage_trigger == 2:  ##iced americano
                cv2.imwrite(f'/home/sdt/workspace/mlmv/liquid_amount/result/iced_americano_result_{now}.jpg', im)
            # os.makedirs(f'{result_dir}/grad_filter', exist_ok=True)
            # cv2.imwrite(f'{result_dir}/grad_filter/{filename}', im)

            num_of_pixel = meaningful_inflection_points[-1] - cup_top_bottom[-1]

            mm_per_pixel = 0.208705357  ##fixed
            final_result = 0.208705357 * num_of_pixel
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