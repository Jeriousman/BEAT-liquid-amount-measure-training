



###The most well done edge detection##
## Use conda env 'ader'
##1. 원하는 컵과 음료의 에지만 따온다
##2. 어디가 에지고 어디가 

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import pickle
from datetime import datetime


def crop_ROI(image_path, mask_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path)
    mask[mask > 1] = 1
    masked_image_ROI = image*mask
    return masked_image_ROI


def scharr_edge_detection(image):
    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply Scharr operator to find the x and y gradients
    Gx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    Gy = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    # Compute the gradient magnitude
    gradient_magnitude = cv2.magnitude(Gx, Gy)
    return gradient_magnitude


now = datetime.now()
now = now.strftime('%Y%m%d_%H:%M:%S')
start_time = time.time()

img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'

if beverage_trigger == 1: ##hot americano
    mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_mask.jpg"

elif beverage_trigger == 2: ##iced americano
    mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_mask.jpg"

img_ROI = crop_ROI(image_path=img_path,
         mask_path=mask_path)
original_image = cv2.imread(img_path)


def main(img):
    if img is None:
        print("Error: Image not found.")
        return
    
    # Detect edges using Scharr operator
    edges = scharr_edge_detection(img)
    edges[edges > 100]
    _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano

    return edges, th_edges

if __name__ == "__main__":
    edges, th_edges = main(img_ROI)
   
    grad_list = []
    grad_dict = {}
    inflection_points = []


    if beverage_trigger == 1: ##hot americano



        for i in reversed(range(th_edges.shape[0])):

            grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
            if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
                print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                img_ROI[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                inflection_points.append(i)

        meaningful_inflection_points = []
        meaningful_inflection_points.append(1380) ##y좌표 
        print(f"reference point: {meaningful_inflection_points[0]}")
        for x, y in zip(inflection_points[:-1], inflection_points[1:]):
            if meaningful_inflection_points[0] - x > 220: ##200
                # if x - y > 4:
                if x - y > 5: ##60
                    print(f"x: {x}, y: {y}")
                    meaningful_inflection_points.append(x) ##y좌표 

    
    elif beverage_trigger == 2: ##iced americano

        for i in reversed(range(th_edges.shape[0])):

            grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])

            if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
                print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                img_ROI[i:i+20, int(th_edges.shape[1]/2)] = (0,0,255)
                inflection_points.append(i)

        ##iced americano
        meaningful_inflection_points = []
        meaningful_inflection_points.append(inflection_points[0]) ##y좌표 
        print(f"reference point: {meaningful_inflection_points[0]}")
        for x, y in zip(inflection_points[:-1], inflection_points[1:]):
            if meaningful_inflection_points[0] - y > 240: ## 200
                if x - y > 5: ##4
                    print(f"x: {x}, y: {y}")
                    meaningful_inflection_points.append(x) ##y좌표 




    # original_image = cv2.imread(img_path)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), meaningful_inflection_points[1]), radius=7, color=(0, 255, 0), thickness=-1) 
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
    # plt.imshow(original_image)

    if beverage_trigger == 1: ##hot americano
        cv2.imwrite(f'/home/sdt/worksapce/mlmv/liquid_amount/result/hot_americano_result_{now}.jpg', original_image)

    elif beverage_trigger == 2: ##iced americano
        cv2.imwrite(f'/home/sdt/worksapce/mlmv/liquid_amount/result/iced_americano_result_{now}.jpg', original_image)


    

    ##meaningful_inflection_points[1] - 1019 = 24mm
    ## mm per pixel
    num_of_pixel = meaningful_inflection_points[1] - 1019
    # num_of_pixel = 1135 - 1019 ##fixed
    # mm_per_pixel = 24 / (meaningful_inflection_points[1] - 1019)
    mm_per_pixel = 0.21551724137931033 ##fixed
    final_result = 0.21551724137931033*num_of_pixel
    print('='*64)
    print(f'Number of pixel: {num_of_pixel}')
    print('='*64)
    print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
    print('='*64)
    print(f'Final distance: {final_result}mm')
    finish_time = time.time()
    print('='*64)
    print(f'time taken: {finish_time - start_time} seconds')
    































