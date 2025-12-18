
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


####이미지 파일이 아니고 다이렉트로 open cv에서 들여온 numpy array를 사용할 때 
def crop_ROI(image_nparray, mask_path):
    
    image = cv2.cvtColor(image_nparray, cv2.COLOR_BGR2RGB)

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



def meaningful_edge(img):
    ##img from cv2
    # Load the image
    # image = cv2.imread('flower.jpg')
    
    if img is None:
        print("Error: Image not found.")
        return
    
    # Detect edges using Scharr operator
    edges = scharr_edge_detection(img)
    # edges[edges > 100]
    _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano

    # ## Plot the results
    # plt.figure(figsize=(100, 100))

    # ## Original Image
    # plt.subplot(1, 3, 1)
    # plt.imshow(img)
    # ## plt.imshow(cv2.cvtColor(img_ROI, cv2.COLOR_BGR2RGB))
    # plt.title('Original Image')
    # plt.axis('off')

    # ## Scharr Edge Detection
    # plt.subplot(1, 3, 2)
   
    # plt.title('Scharr Edge Detection')
    # plt.axis('off')

    # ## Scharr Edge Detection
    # plt.subplot(1, 3, 3)
    # plt.imshow(th_edges, cmap='gray')
    # plt.title('Scharr th_edges Detection')
    # plt.axis('off')

    # plt.show()
    return edges, th_edges



# def crop_ROI(image_path, mask_path):
#     image = cv2.imread(image_path)
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#     mask = cv2.imread(mask_path)
#     mask[mask > 1] = 1
#     masked_image_ROI = image*mask
#     return masked_image_ROI

# img_path = "/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_img.jpg"
# mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_mask.jpg"



if __name__ == "__main__":
    now = datetime.now()
    #################################
    #     USB Cam 에서 image 받기     # 
    #################################
    # 카메라 연결 (0은 기본 카메라를 의미)
    # camera = cv2.VideoCapture("/Users/hojunseo/Desktop/ml/usbcam_test/KakaoTalk_Photo_2024-12-05-17-49-26 005.jpeg")
    # camera = cv2.VideoCapture(-1)

    camera = cv2.VideoCapture("/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0") ##커피 정량 지그
    #camera = cv2.VideoCapture('/home/sdt/Workspace/hojun/beat/test.jpg')

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 2048)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1536)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # cv2.imwrite("/home/sdt/worksapce/mlmv/liquid_amount/data/test_2048x1536_size2.jpg", frame)

    # dir(cv2)
    cv2.CAP_PROP_FRAME_HEIGHT
    cv2.CAP_PROP_FRAME_WIDTH
    cv2.CAP_PROP_EXPOSURE
    # 카메라 연결 확인
    if not camera.isOpened():
        print("카메라를 열 수 없습니다.")
    else:
        while True:
            # 프레임 읽기
            ret, frame = camera.read()

            # img_path = "/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_img.jpg"
            mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/result/hot_americano_guro_1_mask.jpg"
            ##hot americano
            frame = cv2.imread("/home/sdt/worksapce/mlmv/liquid_amount/hojun.jpg")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            frame.shape


            img_ROI = crop_ROI(image_nparray=frame,
                    mask_path=mask_path)

            # img_ROI = crop_ROI(image_path=img_path,
            #         mask_path=mask_path)

            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges, th_edges = meaningful_edge(img_ROI)


            if trigger_beverage_kind in [1001, 1003, 1005]: ##hot americano 

                grad_list = []
                grad_dict = {}
                inflection_points = []

                for i in reversed(range(th_edges.shape[0])): ##th_edges.shape[0] = H(eight)
                    # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
                    # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
                    # time.sleep(0.1)
                    n = 0
                    grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
                    # sorted(grad_list, reverse=True)
                    # print(th_edges[i, int((th_edges.shape[1]/2))])

                    if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
                        print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                        n+=1
                        img_ROI[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                        # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
                        inflection_points.append(i)



                ## hot americano
                meaningful_inflection_points = []
                # meaningful_inflection_points.append(inflection_points[0])
                for x, y in zip(inflection_points[:-1], inflection_points[1:]):
                    if x - y > 25: ##여기에 써있는 숫자는, 갑자기 그레디언트가 확 바뀌는 지점이 최소한 숫자갯수 만큼의 픽셀이 떨어져 있어야 한다는 것을 표현한 것이다.
                        print(x)
                        meaningful_inflection_points.append([x, y]) ##y좌표 
                        ## meaningful_inflection_points[0]이 이론상 가장 컵 밑과 음료 수면의 지점일 것이다.
                        
                img_ROI = cv2.circle(img=frame, center=(320, meaningful_inflection_points[0][0]), radius=3, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
                img_ROI = cv2.circle(img=frame, center=(320, meaningful_inflection_points[0][1]), radius=3, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
                img_ROI = cv2.cvtColor(img_ROI, cv2.COLOR_BGR2RGB)

            if [1002, 1004, 1006]: ##iced americano

                grad_list = []
                grad_dict = {}
                inflection_points = []

                for i in reversed(range(th_edges.shape[0])):
                    # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
                    # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
                    # time.sleep(0.1)
                    n = 0
                    grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
                    # sorted(grad_list, reverse=True)
                    # print(th_edges[i, int((th_edges.shape[1]/2))])

                    if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
                        print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                        n+=1
                        img_ROI[i:i+5, int(th_edges.shape[1]/2)] = (0,0,255)
                        # img_ROI[i:i+20, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                        # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
                        inflection_points.append(i)


                ## iced americano
                meaningful_inflection_points = []
                # meaningful_inflection_points.append(inflection_points[0])
                for x, y in zip(inflection_points[:-1], inflection_points[1:]):
                    if x - y > 25: ##여기에 써있는 숫자는, 갑자기 그레디언트가 확 바뀌는 지점이 최소한 숫자갯수 만큼의 픽셀이 떨어져 있어야 한다는 것을 표현한 것이다.
                        print(x)
                        meaningful_inflection_points.append([x, y]) ##y좌표 
                        ## meaningful_inflection_points[0]이 이론상 가장 컵 밑과 음료 수면의 지점일 것이다.
                        
                img_ROI = cv2.circle(img=frame, center=(320, meaningful_inflection_points[0][0]), radius=3, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
                img_ROI = cv2.circle(img=frame, center=(320, meaningful_inflection_points[0][1]), radius=3, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
                img_ROI = cv2.cvtColor(img_ROI, cv2.COLOR_BGR2RGB)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


            pixel_distance = meaningful_inflection_points[0][0] - meaningful_inflection_points[0][1] 
            final_result = [pixel_distance, frame]
            with open(f'/home/sdt/worksapce/mlmv/liquid_amount/result/liquid_amount_abnomal_{now}.pkl', 'wb') as f:
                pickle.dump(final_result, f)


            if not ret:
                print("프레임을 읽을 수 없습니다.")
                break

            # plt.subplot(1, 1, 1)
            # plt.imshow(frame)
            # 'q' 키를 누르면 종료
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break







    # # Draw a small circle (of radius 1) to show the center. 


    plt.imshow(img_ROI)

    img_ROI = cv2.circle(img=frame, center=(1536, meaningful_inflection_points[0][0]), radius=8, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
    ##In OpenCV's cv2.circle() function, the center coordinates are specified as (x, y), which follows the (width, height) order.
    img_ROI = cv2.circle(img=frame, center=(1536, meaningful_inflection_points[0][1]), radius=8, color=(0, 0, 255), thickness=-1) 
    # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/hot_americano_result1.jpg', img_ROI)
    cv2.imwrite("/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_result.jpg", img_ROI)

    ##2282-2093 ## 189 pixels







