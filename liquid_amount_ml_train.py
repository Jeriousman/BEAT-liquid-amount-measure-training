

from roboflow import Roboflow
from typing import Union
import json
import yaml
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import os 
# from super_gradients.training import models
# from super_gradients.common.object_names import Models
# from super_gradients.training import Trainer
import random
from ultralytics import YOLO
# import ultralytics
from roboflow import Roboflow
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import cv2
import shutil
import random
import albumentations as A
from tqdm import tqdm
import glob
import torch
import os
import cv2
import shutil
import random
import albumentations as A
from tqdm import tqdm
torch.serialization.add_safe_globals([__import__("numpy").core.multiarray._reconstruct])


# # 필요한 import
# from super_gradients.training.processing import (
#     ComposeProcessing,
#     DetectionLongestMaxSizeRescale,
#     DetectionCenterPadding,
#     StandardizeImage,
#     ImagePermute,
#     DetectionRescale
# )
import torch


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



# DATA_DIR = "Beverage-Surface-Prediction-8"
# TRAINING_STAGE = 'train'
# IMG_DIR = f"{DATA_DIR}/{TRAINING_STAGE}_org/images"   # 원본 이미지
# LABEL_DIR = f"{DATA_DIR}/{TRAINING_STAGE}_org/labels" # 원본 YOLO Pose 라벨(txt)
# AUG_DATA_DIR = f'{DATA_DIR}/{TRAINING_STAGE}_aug'
# os.makedirs(f'{AUG_DATA_DIR}/images', exist_ok=True)
# os.makedirs(f'{AUG_DATA_DIR}/labels', exist_ok=True)
# SAVE_IMG_DIR = f'{AUG_DATA_DIR}/images'
# SAVE_LABEL_DIR = f'{AUG_DATA_DIR}/labels'


########################################################################################################################
"""
1. dataset 가져오기
"""

## 모든 데이터 셋. Augmentation 되어있지 않음 Raw data
# rf = Roboflow(api_key="RLwfowYvK7dlUm2GsaW2")
# project = rf.workspace("sampyocontainer4").project("beverage-surface-prediction-cayvm")
# version = project.version(8)
# dataset = version.download("yolov8")



## 2025-11-26에 만든 데이터 셋 
rf = Roboflow(api_key="RLwfowYvK7dlUm2GsaW2")
project = rf.workspace("sampyocontainer4").project("beverage-surface-prediction-cayvm")
version = project.version(12)
dataset = version.download("yolov8")
                
## 최신 가장 큰 데이터 셋
rf = Roboflow(api_key="RLwfowYvK7dlUm2GsaW2")
project = rf.workspace("sampyocontainer4").project("beverage-surface-prediction-cayvm")
version = project.version(13)
dataset = version.download("yolov8")
                

rf = Roboflow(api_key="RLwfowYvK7dlUm2GsaW2")
project = rf.workspace("sampyocontainer4").project("beverage-surface-prediction-cayvm")
version = project.version(14)
dataset = version.download("yolov8")
                


########################################################################################################################
"""
2. Train/valid/test 데이터 augmentation + YOLO Pose 라벨 저장 (Very important!!)
"""

NUM_AUG = 35                   # 이미지 당 몇 개 augmentation


transform = A.Compose(
    [
        A.Resize(720, 720),          # YOLOv8 학습용 크기
        A.RandomBrightnessContrast(
            brightness_limit=[-0.2, 0.2],
            contrast_limit=[-0.2, 0.2],
            brightness_by_max=True,
            ensure_safe_range=False
        ),
        A.RGBShift(
        r_shift_limit=[-20, 20],
        g_shift_limit=[-20, 20],
        b_shift_limit=[-20, 20]
    )
    ],
    keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),

)


DATA_DIR = "Beverage-Surface-Prediction-14"
TRAINING_STAGE = 'train'
IMG_DIR = f"{DATA_DIR}/{TRAINING_STAGE}/images"   # 원본 이미지
LABEL_DIR = f"{DATA_DIR}/{TRAINING_STAGE}/labels" # 원본 YOLO Pose 라벨(txt)
AUG_DATA_DIR = f'{DATA_DIR}/{TRAINING_STAGE}_aug'
os.makedirs(f'{AUG_DATA_DIR}/images', exist_ok=True)
os.makedirs(f'{AUG_DATA_DIR}/labels', exist_ok=True)
SAVE_IMG_DIR = f'{AUG_DATA_DIR}/images'
SAVE_LABEL_DIR = f'{AUG_DATA_DIR}/labels'



# os.makedirs(SAVE_IMG_DIR, exist_ok=True)
# os.makedirs(SAVE_LABEL_DIR, exist_ok=True)
# label_path = f'{DATA_DIR}/train/labels/p13_hot_2025-08-01-09-48-22-863408_jpg.rf.0433b98aad8afacff26dddfb4ddb62d6.txt'
def load_label(label_path, ori_img_w=2048, ori_img_h=1536, num_keypoints=1):
    """
    YOLO Pose 라벨 구조:
    class x_center y_center w h x1 y1 v1 x2 y2 v2 ...
    """
    bboxes = []
    keypoints = []
    class_labels = []

    with open(label_path, "r") as f:
        
        for line in f.readlines():
            print(line)
            parts = line.strip().split()
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            bboxes.append([xc, yc, w, h])

            kps = [] 
            
            for i in range(num_keypoints):
                x = float(parts[5 + i * 3]) * ori_img_w
                y = float(parts[6 + i * 3]) * ori_img_h
                v = int(parts[7 + i * 3])
                if v > 0:
                    kps.append((x, y))
            keypoints.extend(kps)
            class_labels.append(cls)
            print(kps)
    return bboxes, keypoints, class_labels


def save_label(save_path, bboxes, keypoints, class_labels, aug_img_w=720, aug_img_h=720):
    """
    변환된 bboxes, keypoints를 YOLO Pose 포맷(정규화 좌표)으로 저장
    """
    with open(save_path, "w") as f:
        for bbox, cls in zip(bboxes, class_labels):
            line = f"{cls} " + " ".join([f"{x:.6f}" for x in bbox])
            for kp in keypoints:
                x_norm = kp[0] / aug_img_w ## 
                y_norm = kp[1] / aug_img_h
                line += f" {x_norm:.8f} {y_norm:.8f} 2"  # 2=visible
            # print(line)
            f.write(line + "\n")


# with open('/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-5/train/labels/p13_hot_2025-08-01-09-48-22-863408_jpg.rf.0433b98aad8afacff26dddfb4ddb62d6.txt', 'r') as f:
#     for line in f.readlines():
#         print(line)


img_files = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]



for img_name in tqdm(img_files):
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


    bboxes, keypoints, class_labels = load_label(label_path, num_keypoints=1, ori_img_w=2048, ori_img_h=1536)
    # break

    for n in range(NUM_AUG):
        transformed = transform(
            image=image,
            bboxes=bboxes,
            keypoints=keypoints,
            class_labels=class_labels
        )

        aug_img = transformed["image"]
        aug_bboxes = transformed["bboxes"]
        aug_keypoints = transformed["keypoints"]



        aug_img_name = img_name.replace(".jpg", f"_aug{n}.jpg").replace(".png", f"_aug{n}.png")
        cv2.imwrite(os.path.join(SAVE_IMG_DIR, aug_img_name), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))

        # 라벨 저장
        aug_label_name = aug_img_name.replace(".jpg", ".txt").replace(".png", ".txt")
        
        # with open(os.path.join(SAVE_LABEL_DIR, aug_label_name), "w") as f:
        #     for bbox in aug_bboxes:
        #         cls = class_labels[0]  # single class
        #         line = f"{cls} " + " ".join([f"{x:.6f}" for x in bbox])
        #         # add keypoints
        #         for kp in aug_keypoints:
        #             line += f" {kp[0]:.6f} {kp[1]:.6f} 2"  # 2: visible
        #         f.write(line + "\n")
        
        save_label(os.path.join(SAVE_LABEL_DIR, aug_label_name), aug_bboxes, aug_keypoints, class_labels, aug_img_w=720, aug_img_h=720)
        # save_label(os.path.join(SAVE_LABEL_DIR, aug_label_name), aug_bboxes, aug_keypoints, class_labels,
        #            aug_img.shape[1], aug_img.shape[0])


"""
train폴더를 train_org로 변경
train_aug폴더를 train로 변경,

"""
os.rename(old_folder_path, new_folder_path)



"""
데이터 위치를 옮기고 data.yaml 조정
"""

########################################################################################################################


"""
3. Training a model
"""

from ultralytics import YOLO 

# Load a model
model = YOLO("yolo11n-pose.yaml")  # build a new model from YAML
model = YOLO("yolo11n-pose.pt")  # load a pretrained model (recommended for training)
model = YOLO("yolo11n-pose.yaml").load("yolo11n-pose.pt")  # build from YAML and transfer weights

# Train the model (Train Augmentations together)
results = model.train(data="/home/sdt/workspace/mlmv/liquid_amount/files_to_send/Beverage-Surface-Prediction-14/data.yaml", 
                      epochs=150,)



########################################################################################################################

"""
4. 키포인트 바운딩박스 시각화 코드
"""





# IMG_DIR = SAVE_IMG_DIR
# LABEL_DIR = SAVE_LABEL_DIR
SAVE_DIR = "/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-12/visualized"
os.makedirs(SAVE_DIR, exist_ok=True)


def draw_yolo_pose(img_path, label_path):
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])

        ## 바운딩 박스 (정규화 → 픽셀 좌표 변환)
        """
        xc -> bounding box center x
        yc -> bounding box center y
        bw -> bounding box width (normalized)
        bh -> bounding box height (normalized)
        """
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        ## 바운딩박스 그리기
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        ## 키포인트들 (정규화 -> 픽셀 좌표 변환)
        kps = parts[5:]
        for i in range(0, len(kps), 3):
            kx, ky, v = float(kps[i]), float(kps[i+1]), int(kps[i+2])
            if v > 0:  ## 보이는 경우만
                px, py = int(kx * w), int(ky * h)
                cv2.circle(img, (px, py), 4, (0, 0, 255), -1)  ## 빨간 점으로
    return img


img_files = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]
for img_name in img_files:
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

    if not os.path.exists(label_path):
        continue

    vis_img = draw_yolo_pose(img_path, label_path)

    save_path = os.path.join(SAVE_DIR, img_name)
    cv2.imwrite(save_path, vis_img)




########################################################################################################################

"""
5. Inference
"""

## loading the trained model

# from ultralytics import YOLO 

# # Load a model
# model = YOLO("yolo11n-pose.yaml")  # build a new model from YAML
# model = YOLO("yolo11n-pose.pt")  # load a pretrained model (recommended for training)
# model = YOLO("yolo11n-pose.yaml").load("yolo11n-pose.pt")  # build from YAML and transfer weights


trained_model_weight_path = "/home/sdt/workspace/mlmv/liquid_amount/files_to_send/runs/pose/train4/weights/best.pt"
model = YOLO(trained_model_weight_path)
# model.to('cuda')
model.to('cpu')
model.device

# 폴더 path 설정
im_path = ""

im_dir_path = "/home/sdt/workspace/mlmv/liquid_amount/files_to_send/Beverage-Surface-Prediction-13/test/images"
#inf_dir = "/home/sdt/workspace/mlmv/liquid_amount/mlmv_p13_iced_result"
result_dir_path = f"{im_dir_path}_result/inf_result"
os.makedirs(result_dir_path, exist_ok=True)
os.makedirs(f"{im_dir_path}_result/inf_kp_result", exist_ok=True)
os.makedirs(f"{im_dir_path}_result/inf_ori_size", exist_ok=True)



## https://stackoverflow.com/questions/65467621/what-are-the-numbers-in-torch-transforms-normalize-and-how-to-select-them
transform = transforms.Compose([
    transforms.Resize((640, 640)),  
    # transforms.RandomCrop(224),   
    # transforms.RandomHorizontalFlip(p=0.5),  
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), 
    transforms.ToTensor(),  # Tensor 변환 (0~1 스케일)
    # transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet 기준 평균/표준편차
    #                      std=[0.229, 0.224, 0.225])
])


"""
한 이미지 테스트 용
"""

    
img = cv2.imread(im_path)
plt.imshow(img)

# Access the results
# Process results list
## https://docs.ultralytics.com/modes/predict/#key-features-of-predict-mode
numbering = 0


import time
torch.cuda.is_available()

start_time = time.time() 

resized_img = transform(Image.fromarray(img)) ##torchvision only works with PIL images or torch tensors.
resized_img.shape
resized_img = resized_img.unsqueeze(0)
# results = model(resized_img)  # predict on an image
results = model(resized_img, device='cpu')
# results = model(resized_img, device='cuda')


for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    # result.show()  # display to screen
    result.save(filename=f"{result_dir_path}/{im_path.split('/')[-1]}.jpg")  # save to disk
    numbering += 1

end_time = time.time()
execution_time = end_time - start_time  ##0.03 초 GPU,  약 0.05초 CPU
print(execution_time)




"""
폴더안에 있는 모든 사진 inference
"""



# img.shapex
import glob 
numbering = 0
for im_path in glob.glob(f"{im_dir_path}/*"):
    img = cv2.imread(im_path)

    resized_img = transform(Image.fromarray(img)) ##torchvision only works with PIL images or torch tensors.
    # resized_img.shape
    resized_img = resized_img.unsqueeze(0)
    results = model(resized_img)  # predict on an image

    for result in results:
        boxes = result.boxes  # Boxes object for bounding box outputs
        masks = result.masks  # Masks object for segmentation masks outputs
        keypoints = result.keypoints  # Keypoints object for pose outputs
        probs = result.probs  # Probs object for classification outputs
        obb = result.obb  # Oriented boxes object for OBB outputs
        # result.show()  # display to screen
        result.save(filename=f"{result_dir_path}/{im_path.split('/')[-1]}.jpg")  # save to disk
        numbering += 1

        ##processing resizing original image
        print(keypoints.xy[0][0][0], keypoints.xy[0][0][1])
        resized_img = transform(Image.fromarray(img))
        resized_img = torch.permute(resized_img, (1,2,0))
        resized_img = resized_img.cpu().numpy() 
        resized_img = (resized_img * 255).astype(np.uint8)
        resized_img = np.ascontiguousarray(resized_img)
        # resized_img = cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR)


        ## resized keypoints test
        resized_img = cv2.circle(img=resized_img, center=(int(keypoints.xy[0][0][0]), int(keypoints.xy[0][0][1])), radius=2, color=(0, 255, 0),
                                thickness=-1)  
        # cv2.imwrite(f"{result_dir_path}/inf_kp_result/{im_path.split('/')[-1]}.jpg", resized_img)
        cv2.imwrite(f"{im_dir_path}_result/inf_kp_result/{im_path.split('/')[-1]}.jpg", resized_img)
  

        resized_img = cv2.circle(img=resized_img, center=(int(keypoints.xy[0][0][0]), int(keypoints.xy[0][0][1])), radius=2, color=(0, 255, 0),
                                thickness=-1)  


        # ## original sized keypoints test
        # img = cv2.circle(img=img, center=(int(keypoints.xy[0][0][0]*3.2), int(keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
        #                         thickness=-1) 
        # cv2.imwrite(f"/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-8/inf_ori_size/{im_path.split('/')[-1]}.jpg", img)


        # resized_img = cv2.circle(img=resized_img, center=(int(401.0954), int(640.0000)), radius=7, color=(0, 255, 0),
        #                         thickness=-1)  


        resized_img = cv2.circle(img=resized_img, center=(int(boxes.data[0][0]) +int(boxes.data[0][2] - boxes.data[0][0])//2, int(boxes.data[0][1])), radius=2, color=(0, 255, 0),
                        thickness=-1)  
        plt.imshow(resized_img)



        ##original sized + adjusted keypoints  
        distance_left_right = int(boxes.data[0][2] - boxes.data[0][0])//2
        x_axis_mid_point = int(boxes.data[0][0] + distance_left_right)
        
        ## coffee surface
        img = cv2.circle(img=img, center=(int(x_axis_mid_point*3.2), int(keypoints.xy[0][0][1]*2.4)), radius=5, color=(0, 255, 0),
                                thickness=-1) 
        ## top of coffee cup
        img = cv2.circle(img=img, center=(int(int(int(boxes.data[0][0]) +int(boxes.data[0][2] - boxes.data[0][0])//2)*3.2), 
                        int(boxes.data[0][1]*2.4)), radius=5, color=(0, 255, 0),
                        thickness=-1) 



        # cv2.imwrite(f"{result_dir_path}/inf_ori_size/{im_path.split('/')[-1]}.jpg", img)
        cv2.imwrite(f"{im_dir_path}_result/inf_ori_size/{im_path.split('/')[-1]}.jpg", img)






    # edges = scharr_edge_detection(img)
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

    #     img = cv2.circle(img=img, center=(int(x_axis_mid_point*3.2), int(cup_top_bottom[-1])), radius=10, color=(0, 255, 0),
    #                             thickness=-1) 

    #     plt.imshow(img)


# distance_left_right = int(boxes.data[0][2] - boxes.data[0][0])//2
# x_axis_mid_point = int(boxes.data[0][0] + distance_left_right)



        # resized_img = cv2.circle(img=resized_img, center=(int(boxes.data[0][0]+85), int(keypoints.xy[0][0][1])), radius=7, color=(0, 255, 0),
        #                         thickness=-1)  

"""
H_1 / H_2 = 1536 / 640 = 2.4 ##y  (세로) (width) (위쪽에서 아래쪽으로 증가)
W_1 / W_2 = 2048 / 640 = 3.2 ##x (가로) (height) (왼쪽에서 오른쪽으로 증가)
"""

plt.imshow(img)


int(keypoints.xy[0][0][0])
img2 = cv2.imread(im_path)
type(img2)
img2.shape
resized_img = transform(Image.fromarray(img2))
resized_img.shape
resized_img = torch.permute(resized_img, (1,2,0))
resized_img.size()
resized_img = resized_img.cpu().numpy()  

# 값이 0~1 범위라면 0~255로 변환 필요
resized_img = (resized_img * 255).astype(np.uint8)
resized_img = np.ascontiguousarray(resized_img)

img_ROI = cv2.circle(img=resized_img, center=(int(keypoints.xy[0][0][0]), int(keypoints.xy[0][0][1])), radius=5, color=(255, 0, 0),
                        thickness=-1)
plt.imshow(img_ROI)

########################################################################################################################
########################################################################################################################
########################################################################################################################
########################################################################################################################




















transform = A.Compose([
    A.Resize(640, 640),
    A.HorizontalFlip(p=0.3),
    A.RandomRotate90(p=0.3),
    A.ColorJitter(p=0.3),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
    A.Blur(blur_limit=3, p=0.09),
    
    ToTensorV2()
],
    keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),
    bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'])
)

## yolo pose label format:
## class_id x_center y_center width height x1 y1 v1 x2 y2 v2 ... xk yk vk

# x_center, y_center, width, height: 바운딩박스 (이미지 크기 기준 0~1 정규화)
# x1, y1: keypoint 좌표 (0~1 정규화)
# v: keypoint 가시성 (0: 없음, 1: 보이지 않음, 2: 보임)



transform

resized_img = transform(image = img) ##torchvision only works with PIL images or torch tensors.
resized_img.shape
resized_img = resized_img.unsqueeze(0)
results = model(resized_img)  # predict on an image
 



# 예시
augmented = transform(
    image=image,
    keypoints=keypoints,      # [(x1,y1), (x2,y2), ...]
    bboxes=bboxes,            # [(x_center, y_center, w, h), ...]
    class_labels=labels       # [class1, class2, ...]
)


from roboflow import Roboflow
rf = Roboflow(api_key="RLwfowYvK7dlUm2GsaW2")
project = rf.workspace("sampyocontainer4").project("beverage-surface-prediction-cayvm")
version = project.version(7)
dataset = version.download("yolov8")
                










# Load a model
model = YOLO("yolo11n-pose.yaml")  # build a new model from YAML
model = YOLO("yolo11n-pose.pt")  # load a pretrained model (recommended for training)
model = YOLO("yolo11n-pose.yaml").load("yolo11n-pose.pt")  # build from YAML and transfer weights

# Train the model (Train Augmentations together)
results = model.train(data="/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-5/data.yaml", 
                      epochs=200)

#                       imgsz=640,
# )       
                        # flipud=0.25,          # 상하 뒤집기
                        # fliplr=0.25,          # 좌우 뒤집기
                        # hsv_h=0.015,         # 색조 변형
                        # hsv_s=0.7,           # 채도
                        # hsv_v=0.4,           # 명도
                        # degrees=0.0,
                        # translate=0.1,
                        # scale=0.5,
                        # shear=0.0)





### Validation
# Load a model
model = YOLO("yolo11n-pose.pt")  # load an official model
model = YOLO("/home/sdt/workspace/mlmv/liquid_amount/runs/pose/train10/weights/best.pt")  # load a custom model
# Validate the model
metrics = model.val()  # no arguments needed, dataset and settings remembered

# for img_path in glob.glob('/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-8/test_org/images/*'):
#     results = model(img_path)  # predict on an image

results = model("/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-8/test_org/images") 


numbering = 0
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    # result.show()  # display to screen
    result.save(filename=f"ml_result/result_{numbering}.jpg")  # save to disk
    numbering += 1




## Predict with the model
results = model("/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-8/test_org/images")  # predict on an image
results = model("/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-3/test/images/p13_hot_2025-08-11-11-11-29-792491_jpg.rf.536f86e5b77b35cab6dad70903e4aee2.jpg")  # predict on an image
results = model("/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-3/test/images/p13_hot_2025-08-11-11-11-29-792491_jpg.rf.536f86e5b77b35cab6dad70903e4aee2.jpg")  # predict on an image

img = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/p15_hot_image/p15_hot_2025-08-07 10:12:22.961062_shortage_50mm.jpg")
plt.imshow(img)
# cv2.imshow("Image", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


img2 = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-5/test/images/p13_hot_2025-08-11-11-11-29-792491_jpg.rf.36d1be5a0278c023cbad33fb230ccf93_aug0.jpg")

plt.imshow(img2)



## https://stackoverflow.com/questions/65467621/what-are-the-numbers-in-torch-transforms-normalize-and-how-to-select-them
transform = transforms.Compose([
    transforms.Resize((640, 640)),  # 이미지 리사이즈
    # transforms.RandomCrop(224),     # 랜덤 크롭
    # transforms.RandomHorizontalFlip(p=0.5),  # 좌우 반전
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 색상 변화
    transforms.ToTensor(),  # Tensor 변환 (0~1 스케일)
    # transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet 기준 평균/표준편차
    #                      std=[0.229, 0.224, 0.225])
])



resized_img = transform(Image.fromarray(img2)) ##torchvision only works with PIL images or torch tensors.
resized_img.shape
resized_img = resized_img.unsqueeze(0)
results = model(resized_img)  # predict on an image
 



# Access the results
# Process results list
## https://docs.ultralytics.com/modes/predict/#key-features-of-predict-mode
numbering = 0


for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    # result.show()  # display to screen
    result.save(filename=f"ml_result/result_{numbering}.jpg")  # save to disk
    numbering += 1




























##ultralytics는 pytorch dataset 형식을 지원하지 않기 때문에, 데이터를 미리 만들어놓고 학습시켜야 함. 

# 그럼 Albumentations로 YOLO Pose 라벨까지 포함해 augmentation하고, 이미지 + 라벨을 디스크에 저장하는 풀 파이프라인 코드 사용.
# 이렇게 하면 바로 Ultralytics model.train(data="data.yaml")로 학습 가능
#  Full Python Pipeline: YOLO Pose + Augmentation → 저장


# zz = cv2.imread("/home/sdt/workspace/mlmv/liquid_amount/p13_hot_image/p13_hot_2025-07-28 10:35:08.163308.jpg")
# zz.shape

"""
Train/valid/test 데이터 augmentation + YOLO Pose 라벨 저장 (Very important!!)
"""



NUM_AUG = 25                   # 이미지 당 몇 개 augmentation



transform = A.Compose(
    [
        A.Resize(720, 720),          # YOLOv8 학습용 크기
    ],
    keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"])
)


DATA_DIR = "Beverage-Surface-Prediction-8"
TRAINING_STAGE = 'train'
IMG_DIR = f"{DATA_DIR}/{TRAINING_STAGE}_org/images"   # 원본 이미지
LABEL_DIR = f"{DATA_DIR}/{TRAINING_STAGE}_org/labels" # 원본 YOLO Pose 라벨(txt)
AUG_DATA_DIR = f'{DATA_DIR}/{TRAINING_STAGE}_aug'
os.makedirs(f'{AUG_DATA_DIR}/images', exist_ok=True)
os.makedirs(f'{AUG_DATA_DIR}/labels', exist_ok=True)
SAVE_IMG_DIR = f'{AUG_DATA_DIR}/images'
SAVE_LABEL_DIR = f'{AUG_DATA_DIR}/labels'




# os.makedirs(SAVE_IMG_DIR, exist_ok=True)
# os.makedirs(SAVE_LABEL_DIR, exist_ok=True)


# label_path = f'{DATA_DIR}/train/labels/p13_hot_2025-08-01-09-48-22-863408_jpg.rf.0433b98aad8afacff26dddfb4ddb62d6.txt'
def load_label(label_path, ori_img_w=2048, ori_img_h=1536, num_keypoints=1):
    """
    YOLO Pose 라벨 구조:
    class x_center y_center w h x1 y1 v1 x2 y2 v2 ...
    """
    bboxes = []
    keypoints = []
    class_labels = []

    with open(label_path, "r") as f:
        
        for line in f.readlines():
            print(line)
            parts = line.strip().split()
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            bboxes.append([xc, yc, w, h])

            kps = [] 
            
            for i in range(num_keypoints):
                x = float(parts[5 + i * 3]) * ori_img_w
                y = float(parts[6 + i * 3]) * ori_img_h
                v = int(parts[7 + i * 3])
                if v > 0:
                    kps.append((x, y))
            keypoints.extend(kps)
            class_labels.append(cls)
            print(kps)
    return bboxes, keypoints, class_labels


def save_label(save_path, bboxes, keypoints, class_labels, aug_img_w=720, aug_img_h=720):
    """
    변환된 bboxes, keypoints를 YOLO Pose 포맷(정규화 좌표)으로 저장
    """
    with open(save_path, "w") as f:
        for bbox, cls in zip(bboxes, class_labels):
            line = f"{cls} " + " ".join([f"{x:.6f}" for x in bbox])
            for kp in keypoints:
                x_norm = kp[0] / aug_img_w ## 
                y_norm = kp[1] / aug_img_h
                line += f" {x_norm:.8f} {y_norm:.8f} 2"  # 2=visible
            # print(line)
            f.write(line + "\n")


# with open('/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-5/train/labels/p13_hot_2025-08-01-09-48-22-863408_jpg.rf.0433b98aad8afacff26dddfb4ddb62d6.txt', 'r') as f:
#     for line in f.readlines():
#         print(line)


img_files = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]


for img_name in tqdm(img_files):
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


    bboxes, keypoints, class_labels = load_label(label_path, num_keypoints=1, ori_img_w=2048, ori_img_h=1536)
    # break

    for n in range(NUM_AUG):
        transformed = transform(
            image=image,
            bboxes=bboxes,
            keypoints=keypoints,
            class_labels=class_labels
        )

        aug_img = transformed["image"]
        aug_bboxes = transformed["bboxes"]
        aug_keypoints = transformed["keypoints"]



        aug_img_name = img_name.replace(".jpg", f"_aug{n}.jpg").replace(".png", f"_aug{n}.png")
        cv2.imwrite(os.path.join(SAVE_IMG_DIR, aug_img_name), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))

        # 라벨 저장
        aug_label_name = aug_img_name.replace(".jpg", ".txt").replace(".png", ".txt")
        
        # with open(os.path.join(SAVE_LABEL_DIR, aug_label_name), "w") as f:
        #     for bbox in aug_bboxes:
        #         cls = class_labels[0]  # single class
        #         line = f"{cls} " + " ".join([f"{x:.6f}" for x in bbox])
        #         # add keypoints
        #         for kp in aug_keypoints:
        #             line += f" {kp[0]:.6f} {kp[1]:.6f} 2"  # 2: visible
        #         f.write(line + "\n")
        
        save_label(os.path.join(SAVE_LABEL_DIR, aug_label_name), aug_bboxes, aug_keypoints, class_labels, aug_img_w=720, aug_img_h=720)
        # save_label(os.path.join(SAVE_LABEL_DIR, aug_label_name), aug_bboxes, aug_keypoints, class_labels,
        #            aug_img.shape[1], aug_img.shape[0])






# Load a model
model = YOLO("yolo11n-pose.yaml")  # build a new model from YAML
model = YOLO("yolo11n-pose.pt")  # load a pretrained model (recommended for training)
model = YOLO("yolo11n-pose.yaml").load("yolo11n-pose.pt")  # build from YAML and transfer weights

# Train the model (Train Augmentations together)
results = model.train(data="/home/sdt/workspace/mlmv/liquid_amount/Beverage-Surface-Prediction-8/data.yaml", 
                      epochs=150, )






"""
키포인트 바운딩박스 시각화 코드
"""



# =====================
# 1. 경로 설정
# =====================
IMG_DIR = SAVE_IMG_DIR
LABEL_DIR = SAVE_LABEL_DIR
SAVE_DIR = "visualized"
os.makedirs(SAVE_DIR, exist_ok=True)

# =====================
# 2. 유틸 함수
# =====================
def draw_yolo_pose(img_path, label_path):
    img = cv2.imread(img_path)
    h, w, _ = img.shape

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])

        # 바운딩 박스 (정규화 → 픽셀 좌표 변환)
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        # 바운딩박스 그리기
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 키포인트들 (정규화 → 픽셀 좌표 변환)
        kps = parts[5:]
        for i in range(0, len(kps), 3):
            kx, ky, v = float(kps[i]), float(kps[i+1]), int(kps[i+2])
            if v > 0:  # 보이는 경우만
                px, py = int(kx * w), int(ky * h)
                cv2.circle(img, (px, py), 4, (0, 0, 255), -1)  # 빨간 점

    return img

# =====================
# 3. 실행
# =====================
img_files = [f for f in os.listdir(IMG_DIR) if f.endswith((".jpg", ".png"))]

for img_name in img_files:
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

    if not os.path.exists(label_path):
        continue

    vis_img = draw_yolo_pose(img_path, label_path)

    save_path = os.path.join(SAVE_DIR, img_name)
    cv2.imwrite(save_path, vis_img)








































import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader

# ======================
# 1. Albumentations Transform 정의
# ======================
transform = A.Compose(
    [
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.3),
        A.ColorJitter(p=0.3),
        ToTensorV2()
    ],
    keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"])
)


# ======================
# 2. YOLO Pose Dataset 클래스
# ======================
class YoloPoseDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None, num_keypoints=5):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.num_keypoints = num_keypoints
        self.images = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 이미지 로드 (OpenCV BGR → RGB)
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 라벨 로드
        label_path = os.path.join(self.label_dir, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))
        bboxes, keypoints, class_labels = self._load_label(label_path)

        # Albumentations 적용
        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=bboxes,
                keypoints=keypoints,
                class_labels=class_labels
            )
            image = transformed["image"]
            bboxes = torch.tensor(transformed["bboxes"], dtype=torch.float32)
            keypoints = torch.tensor(transformed["keypoints"], dtype=torch.float32)
            class_labels = torch.tensor(transformed["class_labels"], dtype=torch.long)

        return image, bboxes, keypoints, class_labels

    def _load_label(self, label_path):
        """
        YOLO Pose 라벨 구조:
        class x_center y_center w h x1 y1 v1 x2 y2 v2 ... xk yk vk
        """
        bboxes = []
        keypoints = []
        class_labels = []
        with open(label_path, "r") as f:
            for line in f.readlines():
                parts = line.strip().split()
                cls = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                bboxes.append([xc, yc, w, h])
                kps = []
                for i in range(self.num_keypoints):
                    x = float(parts[5 + i * 3])
                    y = float(parts[6 + i * 3])
                    v = int(parts[7 + i * 3])  # 가시성 (0,1,2)
                    if v > 0:  # 좌표가 유효할 때만
                        kps.append((x, y))
                keypoints.extend(kps)
                class_labels.append(cls)
        return bboxes, keypoints, class_labels


# ======================
# 3. Dataset + DataLoader 테스트
# ======================
if __name__ == "__main__":
    dataset = YoloPoseDataset(
        img_dir="datasets/images",
        label_dir="datasets/labels",
        transform=transform,
        num_keypoints=5  # 데이터셋에 있는 keypoint 개수
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    for images, bboxes, keypoints, labels in loader:
        print("Images:", images.shape)          # torch.Size([B, 3, H, W])
        print("BBoxes:", bboxes.shape)          # torch.Size([B, N, 4]) YOLO 포맷
        print("Keypoints:", keypoints.shape)    # torch.Size([?, 2]) 좌표
        print("Labels:", labels)                # torch.Size([B, N])
        break






















# print("Augmented dataset saved!")

# 🔹 사용법

# 원본 이미지/라벨 경로를 IMG_DIR, LABEL_DIR에 맞게 수정

# NUM_AUG : 이미지 당 생성할 augmentation 수

# 실행하면 →

# aug_dataset/images/
# aug_dataset/labels/


# 안에 augmentation된 이미지와 YOLO Pose txt 라벨 생성됨

# 학습용 data.yaml 작성:

# train: aug_dataset/images
# val: aug_dataset/images  # 임시로 val도 동일하게 넣을 수 있음

# nc: 1
# names: ['liquid']


# 학습:

# from ultralytics import YOLO
# model = YOLO("yolo11n-pose.yaml")
# results = model.train(data="data.yaml", epochs=1000, imgsz=640)


# 이렇게 하면 Albumentations를 활용한 커스텀 YOLO Pose augmentation → Ultralytics YOLOv8 학습용 데이터셋을 완전히 자동화할 수 있습니다.

# 원하시면 제가 한 이미지에 여러 keypoints + 다중 클래스까지 완벽히 지원하도록 코드 개선 버전도 만들어 드릴 수 있어요.
# 지금 데이터셋은 클래스 하나 + keypoints 5개 기준으로 짜여 있습니다.

# 그거 만들어 드릴까요?








