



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


def crop_ROI(image_path, mask_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path)
    mask[mask > 1] = 1
    masked_image_ROI = image*mask
    return masked_image_ROI
# img_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/hot-americano.jpg"
# mask_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/hot-americano-mask-bottom.jpg"
# img_path = "/workspace/data/hot-americano.jpg"
# mask_path = "/workspace/data/hot-americano-mask-bottom.jpg"
now = datetime.now()
start_time = time.time()

## P15 hot americano
# img_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/robothead_img_250327_2025-03-27 15:51:41.504896.jpg"
# img_path = "/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_1.jpg"
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_2_1_24mm.jpg'
img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'
im = cv2.imread(img_path)
plt.imshow(im)
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_4_1_26mm.jpg'
mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_mask.jpg"
mask_im = cv2.imread(mask_path)
plt.imshow(mask_im)

# img_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/IMG_20250205_172007.jpg"
# mask_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/Subtract.jpg"
# img_path = "/workspace/data/hot-americano.jpg"
# mask_path = "/workspace/data/hot-americano-mask-bottom.jpg"
##hot americano

img_ROI = crop_ROI(image_path=img_path,
         mask_path=mask_path)

plt.imshow(img_ROI)
img_ROI.shape ##(4096, 3072)

original_image = cv2.imread(img_path)
# original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
plt.imshow(original_image)
# img_ROI.shape ##(4096, 3072)


print(img_ROI.shape) ##(4032, 3024)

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
    edges = scharr_edge_detection(img) ## 물체의 겉면의 컨투어만 따내기 위한 노력
    # plt.imshow(edges) 
    # edges[edges > 100]
    _, th_edges = cv2.threshold(edges, 101, 255, cv2.THRESH_BINARY) ##101 for hot americano, ## 더 찐하게 컨투어만 남기기 위해 BINARY로 edge 필터링
    # plt.imshow(th_edges) 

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
    ## cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/hot_th_edges.jpg', th_edges)
    # cv2.imwrite('/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_th_edges.jpg', th_edges)
    # cv2.imwrite('/home/sdt/worksapce/mlmv/liquid_amount/data/hot_americano_guro_1_edges.jpg', edges)


    grad_list = []
    grad_dict = {}
    inflection_points = []




    ################# previous Finetek version

    # for i in reversed(range(th_edges.shape[0])): ##th_edges.shape[0] = H(eight)
    #     # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
    #     # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
    #     # time.sleep(0.1)
    #     n = 0
    #     grad_list.append(th_edges[i, int((th_edges.shape[1]/2))])
    #     # sorted(grad_list, reverse=True)
    #     # print(th_edges[i, int((th_edges.shape[1]/2))])

    #     if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
    #         print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
    #         n+=1
    #         img_ROI[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
    #         # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
    #         inflection_points.append(i)


    ## 라인 그리기
    # 시작점과 끝점 정의
    start_point = (1000, 1000)  # (x1, y1)
    end_point = (1000, 1536)    # (x2, y2)
    # 선 색상: 파란색 (BGR 형식)
    color = (255, 0, 0)
    # 선 두께
    thickness = 3
    # 선 그리기
    cv2.line(im, start_point, end_point, color, thickness)
    plt.imshow(im)


    ###################################
    ############# latest single 4090 version
    for i in reversed(range(th_edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
        # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
        # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
        # time.sleep(0.1)
        n = 0
        grad_list.append(th_edges[i, int((th_edges.shape[1]/2))]) ##이미지의 딱 중간에 컵이 온다는 가정. 만약 그렇지 않다면?? 미세조정을 한다.
        # sorted(grad_list, reverse=True)
        # print(th_edges[i, int((th_edges.shape[1]/2))])
        if i < 1450:
            if th_edges[i, int((th_edges.shape[1]/2))] > 0.0: ##value는 0 or 255이다.
                print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                n+=1
                img_ROI[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
                inflection_points.append(i)

    plt.imshow(img_ROI)
    zz = th_edges[:,int((th_edges.shape[1]/2))]
                
    # plt.imshow(img_ROI)



    # ## hot americano
    # meaningful_inflection_points = []
    # # meaningful_inflection_points.append(inflection_points[0])
    # for x, y in zip(inflection_points[:-1], inflection_points[1:]):
    #     if x - y > 25: ##여기에 써있는 숫자는, 갑자기 그레디언트가 확 바뀌는 지점이 최소한 숫자갯수 만큼의 픽셀이 떨어져 있어야 한다는 것을 표현한 것이다.
    #         print(x)
    #         meaningful_inflection_points.append([x, y]) ##y좌표 
    #         ## meaningful_inflection_points[0]이 이론상 가장 컵 밑과 음료 수면의 지점일 것이다.
            
    # print(meaningful_inflection_points[0])



    # ## hot americano
    # meaningful_inflection_points = []
    # # meaningful_inflection_points.append(inflection_points[0])
    # for x, y in zip(inflection_points[:-1], inflection_points[1:]):
    #     if x - y > 100:
    #         print(x)
    #         meaningful_inflection_points.append([x, y]) ##y좌표 
            
    plt.imshow(th_edges)
    plt.imshow(img_ROI)
    ##hot americano
    meaningful_inflection_points = []
    meaningful_inflection_points.append(1380) ##y좌표 
    # meaningful_inflection_points.append(inflection_points[0]) ##y좌표 
    print(f"reference point: {meaningful_inflection_points[0]}")
    for x, y in zip(inflection_points[:-1], inflection_points[1:]): 
        if meaningful_inflection_points[0] - x > 220: ##200 최소한 컵 밑에서부터 220 픽셀만큼은 올라간 후부터 계산하자
            # if x - y > 4:
            if x - y > 4: ##60
                print(f"x: {x}, y: {y}")
                meaningful_inflection_points.append(x) ##y좌표 

    th_ = th_edges[:, int((th_edges.shape[1]/2))]
    plt.imshow(th_edges)
    original_image = cv2.imread(img_path)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1139), radius=7, color=(0, 255, 0), thickness=-1) 
    img_ROI = cv2.circle(img=original_image, center=(int(original_image.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
    plt.imshow(original_image)
    cv2.imwrite('./hot_americano_result__1.jpg', original_image)

    ##meaningful_inflection_points[1] - 1019 = 24mm
    ## mm per pixel
    num_of_pixel = meaningful_inflection_points[1] - 1019
    # num_of_pixel = 1135 - 1019 ##fixed
    # mm_per_pixel = 24 / (meaningful_inflection_points[1] - 1019)
    mm_per_pixel = 0.21551724137931033 ##fixed
    
    print('='*64)
    print(f'Number of pixel: {num_of_pixel}')
    print('='*64)
    print(f'mm per pixel: {mm_per_pixel}mm') ##mm_per_pixel -> 0.3287671232876712 mm
    print('='*64)
    print(f'Final distance: {0.21551724137931033*num_of_pixel}mm')
    finish_time = time.time()
    print('='*64)
    print(f'time taken: {finish_time - start_time} seconds')
    # # Draw a small circle (of radius 1) to show the center. 

    # img_ROI = cv2.circle(img=original_image, center=(320, meaningful_inflection_points[0][0]), radius=2, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
    # img_ROI = cv2.circle(img=original_image, center=(320, meaningful_inflection_points[0][1]), radius=2, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
    # img_ROI = cv2.cvtColor(img_ROI, cv2.COLOR_BGR2RGB)
    # plt.imshow(img_ROI)
    # frame = cv2.imread(img_path)
    # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # plt.imshow(frame)


    # pixel_distance = meaningful_inflection_points[0][0] - meaningful_inflection_points[0][1] 
    # final_result = [pixel_distance, frame]
    # with open(f'/home/sdt/worksapce/mlmv/liquid_amount/liquid_amount_{now}.pkl', 'wb') as f:
    #     pickle.dump(final_result, f)



    # img_ROI = cv2.circle(img=original_image, center=(1536, meaningful_inflection_points[0][0]), radius=8, color=(0, 0, 255), thickness=-1) ##center=(x, y) 
    # ##In OpenCV's cv2.circle() function, the center coordinates are specified as (x, y), which follows the (width, height) order.
    # img_ROI = cv2.circle(img=original_image, center=(1536, meaningful_inflection_points[0][1]), radius=8, color=(0, 0, 255), thickness=-1) 
    # # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # # cv2.imwrite('/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/hot_americano_result1.jpg', img_ROI)
    # cv2.imwrite('/workspace/hot_americano_result1.jpg', img_ROI)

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





# camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # ##현재 0.25 0: 자동, 0.25: 수동 설정 # 기존: 0.75 
# camera.set(cv2.CAP_PROP_EXPOSURE, -2)  #-2    #  ##현재 -2 노출 (일부 카메라는 음수 값 사용) # 기존: 0
# camera.set(cv2.CAP_PROP_BRIGHTNESS, 2) #50 ##현재 80 밝기 최대 # 기존: 80 ##숫자가 커지면 커질수록 밝아진다. 20으로 올려봐라 # Range: 0.0 to 1.0 (or different per camera)
# camera.set(cv2.CAP_PROP_CONTRAST, 3) #20  # ##현재 40 대비 최대 # 기존: 40 ##숫자가 작으면 작을수록 아주 완전한 대조가 이루어진다 (아주 진하게 어두워짐) # Range: 0.0 to 1.0 (or different per camera)
# camera.set(cv2.CAP_PROP_GAIN, 64) ## 숫자가 크면 클수록 밝아진다. 조명이 어두운 환경에서는 Gain을 증가시키면 이미지가 밝아지지만, 노이즈도 함께 증가할 수 있습니다. 일반적으로 카메라의 ISO 감도와 비슷한 개념으로 볼 수 있습니다.
# # camera.set(cv2.CAP_PROP_SATURATION, 64) #64 ##채도조절. 값이 낮을수록 색이 옅어지며, 0에 가까우면 흑백 이미지처럼 보일 수 있습니다. 값이 높아지면 색이 더 강렬하고 선명해집니다.
