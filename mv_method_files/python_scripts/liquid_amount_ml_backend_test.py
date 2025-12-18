from datetime import datetime
import time
import json
import uuid
import cv2
import numpy as np
import traceback
from PIL import Image
import os
from torchvision import transforms
from ultralytics import YOLO 


def distance_measure(original_img, result, mm_per_pixel, start_time):
    # breakpoint()
    now = datetime.now()
    result_dir_path = f'/home/sdt/workspace/mlmv/liquid_amount/result/{now.strftime("%Y-%m-%d")}'  
    os.makedirs(result_dir_path, exist_ok = True)
    file_name = str(now).replace(" ", "_") + ".jpg" 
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
        0.7,               # 글자 크기
        (0, 255, 0),       # 초록색
        2,                 # 두께
        cv2.LINE_AA
    )
    ## coffee surface
    img = cv2.circle(img=original_img, center=(int(result.keypoints.xy[0][0][0]*3.2), int(result.keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
                            thickness=-1) 
    # cv2.imwrite(f'{result_dir_path}/{file_name}', img)
    cv2.imwrite(f'./{file_name}', img)

    # mm_per_pixel = 0.20416727 ##(p15+p13)/2에서의             
    #print('='*64)
    ##print(f'Number of pixel: {num_of_pixel}')
    #print('='*64)
    #print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
    #print('='*64)
    #print(f'Final distance: {final_distance}mm')
    #print('='*64)
    #finish_time = time.time()
    #print(f'time taken: {finish_time - start_time} seconds')
    #nowtime = datetime.now()
    return final_distance
 
isBusy = False
device_id = "0003"
try:
    trained_model_weight_path = "/home/sdt/workspace/mlmv/liquid_amount/files_to_send/runs/pose/train4/weights/best.pt"
    model = YOLO(trained_model_weight_path)
    # model.to('cuda')
    model.to('cpu')
    print("Success to load model to cpu!")
    transform = transforms.Compose([
        transforms.Resize((640, 640)),  
        # transforms.RandomCrop(224),   
        # transforms.RandomHorizontalFlip(p=0.5),  
        # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), 
        transforms.ToTensor(),  # Tensor 변환 (0~1 스케일)
        # transforms.Normalize(mean=[0.485, 0.456, 0.406],  ## ImageNet 평균/표준편차
        #                      std=[0.229, 0.224, 0.225])
        ])
    #image_path = "/home/sdt/workspace/mlmv/liquid_amount/files_to_send/test/2025-11-19/test.jpg"
    image_path = f"/home/sdt/workspace/mlmv/liquid_amount/files_to_send/251118_test/hot/hojun_test_1_상.jpg"
    img = cv2.imread(image_path)
    resized_img = transform(Image.fromarray(img))
    ml_results = model(resized_img, device='cpu')

    for ml_result in ml_results:
        start_time = time.time()
        final_distance = distance_measure(original_img=img, result=ml_result, mm_per_pixel=0.20416727, start_time = start_time)

except:
    print(traceback.format_exc())