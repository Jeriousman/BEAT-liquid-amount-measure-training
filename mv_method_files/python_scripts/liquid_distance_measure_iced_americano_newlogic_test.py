



###The most well done edge detection##
## Use conda env 'ader'
##1. 원하는 컵과 음료의 에지만 따온다
##2. 어디가 에지고 어디가 

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image

# filedir = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/amount_prediction_data"
# filename = "KakaoTalk_Photo_2024-12-05-17-49-26 005.jpeg"
# outputdir = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/amount_prediction_data_output"

# ##https://stackoverflow.com/questions/61641204/background-removal-using-opencv-python
# img = cv2.imread(f'{filedir}/{filename}')
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
# thresh = 70  
# im_b = cv2.threshold(img_gray, thresh, 255, cv2.THRESH_BINARY)[1]
# contours, hierarchy = cv2.findContours(image = im_b, mode = cv2.RETR_TREE, method = cv2.CHAIN_APPROX_SIMPLE)
# contours = sorted(contours, key = cv2.contourArea, reverse= True)
# mask = np.ones(img.shape[:2], np.uint8)
# mask.fill(255)
# cv2.drawContours(mask, contours, contourIdx =0 , color =0, thickness = -1)
# new_img = cv2.add(im_b, mask)
# cv2.imwrite('masked.jpg',new_img)
# cv2.imshow('masked.jpg', new_img)
# cv2.waitKey()



#################################
#     USB Cam 에서 image 받기     # 
#################################
# 카메라 연결 (0은 기본 카메라를 의미)
# camera = cv2.VideoCapture("/Users/hojunseo/Desktop/ml/usbcam_test/KakaoTalk_Photo_2024-12-05-17-49-26 005.jpeg")
# camera = cv2.VideoCapture(-1)

# camera = cv2.VideoCapture("/dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0") ##커피 정량 지그
#camera = cv2.VideoCapture('/home/sdt/Workspace/hojun/beat/test.jpg')





# # dir(cv2)
# cv2.CAP_PROP_FRAME_HEIGHT
# cv2.CAP_PROP_FRAME_WIDTH
# cv2.CAP_PROP_EXPOSURE
# # 카메라 연결 확인
# if not camera.isOpened():
#     print("카메라를 열 수 없습니다.")
# else:
#     while True:
#         # 프레임 읽기
#         ret, frame = camera.read()
#         if not ret:
#             print("프레임을 읽을 수 없습니다.")
#             break
#         plt.subplot(1, 1, 1)
#         plt.imshow(frame)


#         # # 프레임 표시
#         # frame = cv2.resize(frame, (640,640))
#         # frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
#         # cv2.imshow("Live Video", frame)
#         # print(frame.shape)
#         #rgb_img = cv2.cvtColor(np_img, cv2.COLOR_BayerRG2RGB)
#         #rgb_img.shape
#         #cv2.imshow('lucid_img', rgb_img)
#         # cv2.imwrite('test_1.jpg', frame)
#         # 'q' 키를 누르면 종료
#         if cv2.waitKey(0) & 0xFF == ord('q'):
#             break


# # frame.shape
# # , cmap='gray')
# # plt.figure(1)
# # plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
# # plt.show()

# # 카메라 및 창 해제
# # camera.release()
# cv2.destroyAllWindows()



# cv2.imwrite('/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_gurobooth_2_different_cam.jpg', frame)





# import cv2
# import numpy as np

# # Read image
# img = cv2.imread(f'{filedir}/{filename}')
# hh, ww = img.shape[:2]

# # threshold on white
# # Define lower and uppper limits
# lower = np.array([180, 180, 180])
# upper = np.array([255, 255, 255])

# # Create mask to only select black
# thresh = cv2.inRange(img, lower, upper)

# # apply morphology
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20,20))
# morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

# # invert morp image
# mask = 255 - morph

# # apply mask to image
# result = cv2.bitwise_and(img, img, mask=mask)


# # save results
# cv2.imwrite('pills_thresh.jpg', thresh)
# cv2.imwrite('pills_morph.jpg', morph)
# cv2.imwrite('pills_mask.jpg', mask)
# cv2.imwrite('pills_result.jpg', result)



# cv2.imshow('thresh', thresh)
# cv2.imshow('morph', morph)
# cv2.imshow('mask', mask)
# cv2.imshow('result', result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()









# filedir = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data"
# filename = "test.jpg"
# mask_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03.jpg"
# image_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03-ori.jpg"
# image = cv2.imread(image_path)
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# # imgplot = plt.imshow(image)
# # plt.show()

# mask = cv2.imread(mask_path)
# # mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
# imgplot = plt.imshow(mask)
# plt.show()
# mask[mask > 1] = 1
# len(np.where(mask  == 1)[0])
# len(np.where(mask  == 0)[0])
# len(np.where(mask  > 1)[0])
# mask
# mask.shape
# # mask = np.repeat(mask, repeats=3, axis=2)
# mask.shape
# mask
# image.shape
# # masked_image = image*mask[...,None]
# masked_image = image*mask
# masked_image.shape
# cv2.imwrite('./test1111.jpg', cv2.cvtColor(masked_image, cv2.COLOR_RGB2BGR))  

# # img.show()
# # cv2.COLOR_BGR2RGB



######################################################
######This is what works now##########################
######################################################
# mask_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03-from-the-bottom.jpg"
# image_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03-ori.jpg"


# ####이미지 파일이 아니고 다이렉트로 open cv에서 들여온 numpy array를 사용할 때 
# def crop_ROI(image_nparray, mask_path):
    
#     image = cv2.cvtColor(image_nparray, cv2.COLOR_BGR2RGB)

#     mask = cv2.imread(mask_path)
#     mask[mask > 1] = 1
#     masked_image_ROI = image*mask
#     return masked_image_ROI, mask


####이미지 파일을 사용할 때
def crop_ROI(image_path, mask_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path)
    mask[mask > 1] = 1
    masked_image_ROI = image*mask
    return masked_image_ROI, mask

# ##hot americano
# img_ROI = crop_ROI(image_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/hot-americano.jpg",
#          mask_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/hot-americano-mask-bottom.jpg")


start_time = time.time()
# img_ROI.shape ##(4096, 3072)
# img_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/robothead_img_250327_2025-03-27_15:14:39.171086.jpg"
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_20250331_1.jpg'
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_20250331_2_1_24-5mm.jpg'
img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_20250331_3_1_27mm.jpg'
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_20250331_4_1_29mm.jpg'
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/25mm_20250331_1.jpg'
# img_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/P15_ice_americano.jpg"
mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/P13_iced_americano_mask.jpg"
##iced americano
img_ROI, mask = crop_ROI(image_path=img_path, mask_path=mask_path)

original_image = cv2.imread(img_path)
original_mask = cv2.imread(mask_path)

plt.imshow(original_image)
plt.imshow(original_mask)

img_ROI.shape ##(4032, 3024)

# img_ROI = crop_ROI(image_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03-ori.jpg",
#          mask_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03.jpg")

# filedir = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data"
# filename = "test.jpg"

def scharr_edge_detection(image):
    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Scharr operator to find the x and y gradients
    Gx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
    Gy = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
    
    # Compute the gradient magnitude
    gradient_magnitude = cv2.magnitude(Gx, Gy)
    
    return gradient_magnitude



def main(img):
    ##img from cv2
    # Load the image
    # image = cv2.imread('flower.jpg')
    
    if img is None:
        print("Error: Image not found.")
        return
    
    # Detect edges using Scharr operator
    edges = scharr_edge_detection(img)
    edges[edges > 100]
    # ret, th_edges = cv2.threshold(edges, 240, 255, cv2.THRESH_BINARY_INV) ##101 for hot americano cv2.THRESH_BINARY_INV
    ret, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano cv2.THRESH_BINARY_INV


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

if __name__ == "__main__":
    edges, th_edges = main(img_ROI)
    plt.imshow(edges)
    plt.imshow(th_edges)
    # th_edges = th_edges*cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) 
    # cv2.imwrite("/home/sdt/worksapce/mlmv/liquid_amount/data/iced_americano_gurobooth_6_different_cam_mask_th_edges.jpg", th_edges)
    # cv2.imwrite("/home/sdt/worksapce/mlmv/liquid_amount/data/iced_americano_gurobooth_6_different_cam_mask_edges.jpg", edges)
    grad_list = []
    grad_dict = {}
    inflection_points = []

    for i in reversed(range(th_edges.shape[0])):
        # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
        # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
        # time.sleep(0.1)
        n = 0
        grad_list.append(th_edges[i, int((th_edges.shape[1]/2))]) ##이미지의 폭 딱 중간에 컵이 놓인다는 가정
        # sorted(grad_list, reverse=True)
        # print(th_edges[i, int((th_edges.shape[1]/2))])

        if th_edges[i, int((th_edges.shape[1]/2))] > 0.0: ##이미지의 폭 딱 중간에 컵이 놓인다는 가정
            print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
            n+=1
            img_ROI[i:i+20, int(th_edges.shape[1]/2)] = (0,0,255)
            # img_ROI[i:i+20, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
            # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
            inflection_points.append(i)


    plt.imshow(img_ROI)
    plt.imshow(th_edges)

    # cv2.imwrite(f'{outputdir}/output_{filename}', image)
    # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/dayeon.jpg', img_ROI)
    # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/dayeonzzz.jpg', th_edges)

    # ## hot americano
    # meaningful_inflection_points = []
    # for x, y in zip(inflection_points[:-1], inflection_points[1:]):
    #     if x - y > 170:
    #         print(x)
    #         meaningful_inflection_points.append(x) ##y좌표 



    # ## hot americano
    # meaningful_inflection_points = []
    # # meaningful_inflection_points.append(inflection_points[0])
    # for x, y in zip(inflection_points[:-1], inflection_points[1:]):
    #     if x - y > 25: ##여기에 써있는 숫자는, 갑자기 그레디언트가 확 바뀌는 지점이 최소한 숫자갯수 만큼의 픽셀이 떨어져 있어야 한다는 것을 표현한 것이다.
    #         print(x, y)
    #         meaningful_inflection_points.append([x, y]) ##y좌표 
            





    # ##iced americano
    # meaningful_inflection_points = []
    # meaningful_inflection_points.append(inflection_points[0]) ##y좌표 
    # print(f"reference point: {meaningful_inflection_points[0]}")
    # for x, y in zip(inflection_points[:-1], inflection_points[1:]):
    #     if meaningful_inflection_points[0] - y > 25:
    #         if x - y > 4:
    #             print(f"x: {x}, y: {y}")
    #             meaningful_inflection_points.append(x) ##y좌표 
    class MyCustomError(Exception):
        pass


    ##iced americano
    meaningful_inflection_points = []
    # meaningful_inflection_points.append(inflection_points[0]) ##y좌표 
    meaningful_inflection_points.append(1380) ##y좌표 
    print(f"reference point: {meaningful_inflection_points[0]}")
    for x, y in zip(inflection_points[:-1], inflection_points[1:]):
        try:
            if meaningful_inflection_points[0] - x > 210: ## 200
                if 1120 < x < 1180:
                    if x - y > 6: ##4
                        print(f"x: {x}, y: {y}")
                        meaningful_inflection_points.append([x, y]) ##y좌표 1147이 정량위치 
                    else:
                        raise MyCustomError("변화량에 큰변화가 없습니다")
                else:
                    MyCustomError("정량감지는 무조건 y축 1120 ~ 1180 픽셀 사이에서 이루어져야 합니다! 그게아니라면 말도안되는 양이라는 거에요.")
            else:
                MyCustomError("컵 밑바닥과 계산최소시작점은 210 픽셀이상 떨어져 있어야 합니다!!")

        except MyCustomError as e:
            # raise된 예외가 여기로 넘어와서 처리됨
            print("예외 발생:", e)
   
    meaningful_inflection_points.append(1019) ##y좌표 



user_input = "abc"

try:
    if isinstance(user_input, str):
        if user_input.isdigit():
            number = int(user_input)
            if number > 10:
                print("모든 조건 통과! 숫자:", number)
            else:
                raise ValueError("숫자가 10보다 작거나 같습니다.")
        else:
            raise ValueError("입력이 숫자가 아닙니다.")
    else:
        raise TypeError("입력이 문자열이 아닙니다.")
except (TypeError, ValueError) as e:
    print("예외 발생:", e)

print("프로그램 계속 실행됨")




try:
    if isinstance(user_input, str):
        if user_input.isdigit():
            number = int(user_input)
            if number > 10:
                print("모든 조건 통과! 숫자:", number)
            else:
                raise ValueError("숫자가 10보다 작거나 같습니다.")
        else:
            raise ValueError("입력이 숫자가 아닙니다.")
    else:
        raise TypeError("입력이 문자열이 아닙니다.")
except (TypeError, ValueError) as e:
    print("예외 발생:", e)

print("프로그램 계속 실행됨")




    # cv2.circle(img_ROI, (1536, 2281), 8, (0, 0, 255), -1, cv2.LINE_AA)
    # cv2.circle(img_ROI, (1536, 2092), 8, (0, 0, 255), -1, cv2.LINE_AA)

    original_image = cv2.imread(img_path)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), meaningful_inflection_points[1]), radius=7, color=(0, 255, 0), thickness=-1) 
    # img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1118), radius=5, color=(0, 255, 0), thickness=-1) 
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
    plt.imshow(original_image)
    plt.imshow(th_edges)
    # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/iced_americano_result3.jpg', img_ROI)
    cv2.imwrite('./iced_americano_result__1.jpg', original_image)

    ##meaningful_inflection_points[1] - 1019 = 24mm
    ## mm per pixel
    num_of_pixel = meaningful_inflection_points[1] - 1019
    # num_of_pixel = 1135 - 1019
    # mm_per_pixel = 25 / (1135 - 1019)
    mm_per_pixel = 0.21551724137931033
    print('='*64)    
    print(f'Number of pixel: {num_of_pixel}')
    print('='*64)
    print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.21551724137931033mm
    print('='*64)
    print(f'Final distance: {mm_per_pixel*num_of_pixel}mm')
    finish_time = time.time()
    print('='*64)
    print(f'time taken: {finish_time - start_time} seconds')

    # #247:23nn
    # #1359 -1112

    # # # Draw a small circle (of radius 1) to show the center. 
    # # img_ROI = cv2.circle(img=img_ROI, center=(1536, 2480), radius=8, color=(0, 0, 255), thickness=-1) ##center=(x, y)
    # # img_ROI = cv2.circle(img=img_ROI, center=(1536, 2067), radius=8, color=(0, 0, 255), thickness=-1) 
    # # th_edges = cv2.circle(img=th_edges, center=(1851, 1536), radius=100, color=(0, 0, 255), thickness=-1) 
    # # # cv2.circle(th_edges, (1851, 1536), radius=100, color=(0, 0, 255), thickness=50) 
    # # # cv2.imshow('aaa',th_edges)
    # # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/iced_americano_result.jpg', img_ROI)
    # # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/dayzzeonzzzzz.jpg', th_edges)

    # # img_ROI = cv2.circle(img=original_image, center=(320, 468), radius=2, color=(0, 0, 255), thickness=-1) ##center=(y, x)
    # # img_ROI = cv2.circle(img=original_image, center=(320, 405), radius=2, color=(0, 0, 255), thickness=-1) 
    # # img_ROI = cv2.cvtColor(img_ROI, cv2.COLOR_BGR2RGB)
    # # plt.imshow(img_ROI)

    # # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # plt.imshow(img_ROI)
    # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/iced_americano_result3.jpg', img_ROI)

    # ##2282-2093 ## 189 pixels












































# def main():
#     # Load the image
#     image = cv2.imread(f'{filedir}/{filename}')
    
#     # if image is None:
#     #     print("Error: Image not found.")
#     #     return
#     # image[0:50, 0:50] = (0,0,255)
#     # Detect edges using Scharr operator
#     edges = scharr_edge_detection(img_ROI)
#     # np.argwhere(edges > 100)
#     # edges[1823,1358]
#     # int(edges[edges > 500][0])
#     # edges[edges > 1000]
#     # edges[edges == 0]
#     _, th_edges = cv2.threshold(edges, 254, 255, cv2.THRESH_BINARY)
#     plt.imshow(th_edges)
#     # _, th_edges = cv2.threshold(edges, 254, 255, cv2.THRESH_TOZERO)
#     # Plot the results
#     plt.figure(figsize=(25, 25))
#     # cv2.drawMarker(th_edges, (150,600),(255,0,255), markerType=cv2.MARKER_STAR, 
#     # markerSize=100, thickness=100, line_type=cv2.LINE_AA)
#     # cv2.imwrite('test.jpg',image)

#     # Original Image
#     plt.subplot(1, 3, 1)
#     plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
#     plt.title('Original Image')
#     plt.axis('off')

#     # Scharr Edge Detection
#     plt.subplot(1, 3, 2)
#     plt.imshow(th_edges)#, #cmap='gray')
#     plt.title('Scharr Edge Detection')
#     plt.axis('off')
#     cv2.imwrite('test.jpg',th_edges)

#     plt.subplot(1, 3, 3)
#     plt.imshow(th_edges, cmap='gray')
#     plt.title('cv2.threshold')
#     plt.axis('off')

#     plt.show()
#     return th_edges

# if __name__ == "__main__":
#     image = cv2.imread(f'{filedir}/{filename}')
#     th_edges = main()
#     th_edges.shape
#     # th_edges.shape[0]/2
#     grad_list = []
#     grad_dict = {}
#     for i in range(th_edges.shape[0]):
#         # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
#         # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
#         # time.sleep(0.1)
#         n = 0
#         grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
#         # sorted(grad_list, reverse=True)
#         # print(th_edges[i, int((th_edges.shape[1]/2))])

#         if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
#             print(i, int((th_edges.shape[1]/2)), th_edges[i, int((th_edges.shape[1]/2))])
#             n+=1
#             image[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255)
#             # if n==2:
#                 # break
#     cv2.imwrite(f'{outputdir}/output_{filename}', image)



#     # plt.subplot(1, 1, 1)
#     # plt.imshow(image)#, #cmap='gray')
#     # # plt.title('Scharr Edge Detection')
#     # plt.axis('off')
#     # plt.savefig('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/new/new.png')



#  grad_list = []
#     grad_dict = {}
#     for i in range(th_edges.shape[0]):
#         # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
#         # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
#         # time.sleep(0.1)
#         n = 0
#         grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
#         # sorted(grad_list, reverse=True)
#         # print(th_edges[i, int((th_edges.shape[1]/2))])

#         if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
#             print(i, int((th_edges.shape[1]/2)), th_edges[i, int((th_edges.shape[1]/2))])
#             n+=1
#             image[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255)
#             # if n==2:
#                 # break
#     cv2.imwrite(f'{outputdir}/output_{filename}', image)


# new = cv2.imread(f'{outputdir}/{filename}')
# new = cv2.imread(f'/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/pills_result.jpg')
# ## 0,255,0 인것은 1, 아닌것은 0으로 만들고
# ## 1인것들의 인덱스만 가져와서 



# indices = np.where(np.all(new == (0,0,255), axis=-1))
# indices

# def cal_pixel_dist(indices):
#     diff_parts = []
#     for idx in indices:
#         diff_parts.append(idx[0])
#         for i, row_idx in enumerate(idx):
#             if idx[i] == max(idx):
#                 continue
#             if abs(idx[i] - idx[i+1]) > 10:
#                 print(f'different part. Row idx: {idx[i+1]}')
#                 # print(max(idx))
#                 diff_parts.append(idx[i+1])
#         break
#     return diff_parts
    
# distance_list = cal_pixel_dist(indices)

# i = 175
# image[i:i+1, int(th_edges.shape[1]/2)] = (255,0,0)
# cv2.imwrite(f'/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/new/{filename}_out_test.png', image)






# new[13, 87] = (255,0,0)
# new[33, 87] = (255,0,0)
# plt.subplot(1, 1, 1)
# plt.imshow(new)#, #cmap='gray')
# # plt.title('Scharr Edge Detection')

