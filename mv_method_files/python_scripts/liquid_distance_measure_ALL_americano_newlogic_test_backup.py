



###The most well done edge detection##
## Use conda env 'ader'
##1. 원하는 컵과 음료의 에지만 따온다
##2. 어디가 에지고 어디가 
import glob
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import pickle
from datetime import datetime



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
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_4_1_26mm.jpg'
# im = cv2.imread(img_path)
# plt.imshow(im)
# img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_4_1_26mm.jpg'
# mask_path = "/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_mask.jpg"
# mask_im = cv2.imread(mask_path)
# plt.imshow(mask_im)

# img_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/IMG_20250205_172007.jpg"
# mask_path = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/Subtract.jpg"
# img_path = "/workspace/data/hot-americano.jpg"
# mask_path = "/workspace/data/hot-americano-mask-bottom.jpg"
##hot americano

# img_ROI = crop_ROI(image_path=img_path,
#          mask_path=mask_path)

# plt.imshow(img_ROI)
# img_ROI.shape ##(4096, 3072)

# original_image = cv2.imread(img_path)
# # original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
# plt.imshow(original_image)
# # img_ROI.shape ##(4096, 3072)


# print(img_ROI.shape) ##(4032, 3024)

# img_ROI = crop_ROI(image_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03-ori.jpg",
#          mask_path="/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data/ho-03.jpg")

# filedir = "/home/sdt/Workspace/hojun/beat/liquid_amount_analysis/data"
# filename = "test.jpg"


import cv2

# 이미지 불러오기 (컬러)
rgb_img = cv2.imread("/home/sdt/worksapce/mlmv/liquid_amount/2025-07-10_p13_water.jpg")
mask_img = cv2.imread("/home/sdt/worksapce/mlmv/liquid_amount/P13_mask_new_20250711.jpg")

# 이미지 크기 맞추기 (img1 기준으로)
# rgb_img = cv2.resize(rgb_img, (mask_img.shape[1], mask_img.shape[0]))

# 알파 블렌딩: img1 * alpha + img2 * beta + gamma
alpha = 0.7  # img1 비중
beta = 1.0 - alpha  # img2 비중
blended = cv2.addWeighted(rgb_img, alpha, mask_img, beta, 0)
plt.imshow(blended)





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


    # logic_type = 'original'
    coffee_type = "iced" ##iced ##hot
    p_point = 'p15'
    result_dir = f'/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result_new'
    for img_path in glob.glob(f'/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_image/*'):

        # break
    # for img_path in glob.glob('/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_image/*'):
    # for img_path in glob.glob('/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_image/*'):
    # for img_path in glob.glob('/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_image/*'):
        
        # img_path = "/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_image/P13_iced_americano_20250331_2_2_24-5mm.jpg"
        # im = cv2.imread(img_path)
        # plt.imshow(im)
        # mask_path = f"/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_americano_mask.jpg"
        mask_path = f"/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_americano_mask.jpg"
        # mask_im = cv2.imread(mask_path)

        img_ROI = crop_ROI(image_path=img_path,
                mask_path=mask_path)

        edges, th_edges = main(img_ROI)


        grad_list = []
        grad_dict = {}
        inflection_points = []








# ########################################################################################################################

        # # ## 라인 그리기
        # # # 시작점과 끝점 정의
        # # start_point = (940, 1000)  # (x1, y1)
        # # end_point = (1060, 1000)    # (x2, y2)
        # # # 선 색상: 파란색 (BGR 형식)
        # # color = (255, 0, 0)
        # # # 선 두께
        # # thickness = 3
        # # # 선 그리기

        # # # img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'
        # # im = cv2.imread(img_path)
        # # plt.imshow(im)

        # # cv2.line(im, start_point, end_point, color, thickness)
        # # plt.imshow(im)


        # edge_grad_list = []
        # edge_inflection_points = []


        # ###################################
        # ############# latest single 4090 version
        # for i in reversed(range(edges.shape[0])): ##th_edges.shape[0] 행의 길이 (높이)를 낮은 곳부터 위로 for loop
        #     # grad_list.append(th_edges[int((th_edges.shape[0]/2)), i])
        #     # grad_dict.update({keys[i]: values[i]} 'value':th_edges[int((th_edges.shape[0]/2)), i]})
        #     # time.sleep(0.1)
        #     n = 0
        #     edge_grad_list.append(edges[i, int((edges.shape[1]/2))]) ##이미지의 딱 중간에 컵이 온다는 가정. 만약 그렇지 않다면?? 미세조정을 한다.
        #     # sorted(grad_list, reverse=True)
        #     # print(th_edges[i, int((th_edges.shape[1]/2))])

        #     if edges[i, int((edges.shape[1]/2))] > 0.0:
        #         print(f"{i, int((edges.shape[1]/2))}, value: {edges[i, int((edges.shape[1]/2))]}")
        #         n+=1
        #         img_ROI[i:i+4, int(edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
        #         # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
        #         edge_inflection_points.append(i)

        # decending_grads = np.sort(edges[:, int((edges.shape[1]/2))])[::-1]
        # decending_grads_idx = np.argsort(edges[:, int((edges.shape[1]/2))])[::-1]
        # decending_grads_idx[:30]


        # # start_point = (1024-60, 1029)  # (x1, y1)
        # # end_point = (1024+60, 1029)    # (x2, y2)
        # # # 선 색상: 파란색 (BGR 형식)
        # # color = (255, 0, 0)
        # # # 선 두께
        # # thickness = 3
        # # # img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'
        # # im = cv2.imread(img_path)
        # # plt.imshow(im)
        # # cv2.line(im, start_point, end_point, color, thickness)
        # # plt.imshow(im)


        # # # 선 그리기
        # # len(edges[1127,1024-60:1024+60])
        # # np.count_nonzero(edges[1127,1024-60:1024+60])

        # float(np.mean(edges[1196, 1024-60:1024+60]))
        # float(np.mean(edges[1156, 1024-60:1024+60]))

        
        # indice = []
        # counts = []
        # grad_mean = []
        # idx_counts_gradmean = []
        # for idx in decending_grads_idx[:30]:
        #     # if (np.count_nonzero(edges[idx-1:idx+2,1024-60:1024+60]) >= (edges[idx-1:idx+2,1024-60:1024+60].shape[0]*edges[idx-1:idx+2,1024-60:1024+60].shape[1])-2) and (int(idx) < 1200):
        #     if (int(idx) < 1200):
        #         indice.append(int(idx))
        #         counts.append(np.count_nonzero(edges[idx-1:idx+2,1024-60:1024+60]))
        #         grad_mean.append(float(np.mean(edges[idx-1:idx+2, 1024-60:1024+60])))
        #         idx_counts_gradmean.append([int(idx),np.count_nonzero(edges[idx-1:idx+2,1024-60:1024+60]), float(np.mean(edges[idx-1:idx+2, 1024-60:1024+60]))])
        #     elif int(idx) > 1200:
        #         pass 
                
        
        # max(indice)
        # indice.sort(reverse=True)
        # indice[0]
        # ## 그래디언트 평균이 제일큰 인덱스 찾기 
        # indice[grad_mean.index(max(grad_mean))]
        # indice[grad_mean.index(max(grad_mean))]
        # max(counts)
        # print(indice)
        # # im = cv2.imread(img_path)
        # # img_ROI = cv2.circle(img=im, center=(1024, 1142), radius=4, color=(0, 255, 0), thickness=-1) ##center=(y, x)
        # # plt.imshow(im)
        # # img_path = '/home/sdt/worksapce/mlmv/liquid_amount/P15_hot_americano_20250331_3_1_25mm.jpg'
        
        # # plt.imshow(im)
        # im = cv2.imread(img_path)
        # img_ROI = cv2.circle(img=im, center=(1024, indice[grad_mean.index(max(grad_mean))]), radius=4, color=(0, 255, 0), thickness=-1) ##center=(y, x)
        # # img_ROI = cv2.circle(img=im, center=(1024, indice[0]), radius=4, color=(0, 255, 0), thickness=-1) ##center=(y, x)
        # plt.imshow(im)
        # filename = img_path.split('/')[-1]#.strip('.jpg')
        
        # # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_result/{filename}", im)
        # # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_result/index/{filename}", im)
        # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_result/gradmean/{filename}", im)

        # "1103이 위에 마지노선"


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

            if th_edges[i, int((th_edges.shape[1]/2))] > 0.0:
                print(f"{i, int((th_edges.shape[1]/2))}, value: {th_edges[i, int((th_edges.shape[1]/2))]}")
                n+=1
                img_ROI[i:i+4, int(th_edges.shape[1]/2)] = (0,0,255) ##빨간색으로 칠하기 
                # th_edges[i:i+4, int(th_edges.shape[1]/2)] = 125
                inflection_points.append(i)



                

        ##hot americano
        meaningful_inflection_points = []
        meaningful_inflection_points.append(1380) ##y좌표 
        # meaningful_inflection_points.append(inflection_points[0]) ##y좌표 
        print(f"reference point: {meaningful_inflection_points[0]}")
        for x, y in zip(inflection_points[:-1], inflection_points[1:]):
            if meaningful_inflection_points[0] - x > 220: ##200
                # print(f"xy:{x} {y}")
                # if x - y > 4:
                if x - y >= 2: ##60
                    print(f"x: {x}, y: {y}")
                    meaningful_inflection_points.append(x) ##y좌표 



        filtered_inflection_points = [n for n in meaningful_inflection_points if n < 1200 and n > 1100] 

        decending_grads = np.sort(th_edges[:, int((th_edges.shape[1]/2))])[::-1]
        decending_grads_idx = np.argsort(th_edges[:, int((th_edges.shape[1]/2))])[::-1]
        decending_grads_idx[:30]

        indice = []
        counts = []
        grad_mean = []
        idx_counts_gradmean = []
        if filtered_inflection_points != 0:
            print("original+updated logic applied")
            for idx in filtered_inflection_points:
                # if (np.count_nonzero(edges[idx-1:idx+2,1024-60:1024+60]) >= (edges[idx-1:idx+2,1024-60:1024+60].shape[0]*edges[idx-1:idx+2,1024-60:1024+60].shape[1])-2) and (int(idx) < 1200):
                if (int(idx) < 1200):
                    indice.append(int(idx))
                    counts.append(np.count_nonzero(th_edges[idx-1:idx+2,1024-60:1024+60]))
                    grad_mean.append(float(np.mean(th_edges[idx-1:idx+2, 1024-60:1024+60])))
                    idx_counts_gradmean.append([int(idx),np.count_nonzero(th_edges[idx-1:idx+2,1024-60:1024+60]), float(np.mean(th_edges[idx-1:idx+2, 1024-60:1024+60]))])
                elif int(idx) > 1200:
                    pass 
                else:
                    print('Meaningful result was not detected.')


            indice.sort(reverse=True)
            indice[0]
            ## 그래디언트 평균이 제일큰 인덱스 찾기 
            max_grad_mean = indice[grad_mean.index(max(grad_mean))]
            ## 주변 그래디언트가 있는 값이 발견된 셀이 가장 많은 것의 인덱스 찾기
            max_counts = indice[counts.index(max(counts))]

            os.makedirs(result_dir, exist_ok=True)
            ##Grad mean filtering
            im = cv2.imread(img_path)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), max_grad_mean), radius=5, color=(0, 255, 0), thickness=-1) 
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
            # plt.imshow(im)
            filename = img_path.split('/')[-1]#.strip('.jpg')
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_result_original/{filename}", im)
            os.makedirs(f'{result_dir}/gradmean', exist_ok=True)
            cv2.imwrite(f'{result_dir}/gradmean/{filename}', im)
            print(f"saved at {result_dir}/gradmean/{filename}")
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/gradmean{filename}", im)
            # print(f"saved at /home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/gradmean/{filename}")


            ##neighborhood grad count filtering
            im = cv2.imread(img_path)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), max_counts), radius=5, color=(0, 255, 0), thickness=-1) 
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
            plt.imshow(im)
            filename = img_path.split('/')[-1]#.strip('.jpg')
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_result_original/{filename}", im)
            os.makedirs(f'{result_dir}/count', exist_ok=True)
            cv2.imwrite(f'{result_dir}/count/{filename}', im)
            print(f"saved at {result_dir}/count/{filename}")
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/count/{filename}", im)
            # print(f"saved at /home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/count/{filename}")

            ##first index filtering
            im = cv2.imread(img_path)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), indice[0]), radius=5, color=(0, 255, 0), thickness=-1) 
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
            plt.imshow(im)
            filename = img_path.split('/')[-1]#.strip('.jpg')
            os.makedirs(f'{result_dir}/topindex', exist_ok=True)
            cv2.imwrite(f'{result_dir}/topindex/{filename}', im)
            print(f"saved at {result_dir}/topindex/{filename}")
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p15_hot_result_original/{filename}", im)
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/original/{filename}", im)
            # print(f"saved at /home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/original/{filename}")



        # else:
    
            im = cv2.imread(img_path)

            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1380), radius=7, color=(0, 255, 0), thickness=-1) ##center=(y, x)
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), meaningful_inflection_points[1]), radius=5, color=(0, 255, 0), thickness=-1) 
            img_ROI = cv2.circle(img=im, center=(int(im.shape[1]/2), 1019), radius=7, color=(0, 255, 0), thickness=-1)
            # plt.imshow(im)

            os.makedirs(f'{result_dir}/original', exist_ok=True)
            cv2.imwrite(f'{result_dir}/original/{filename}', im)
            print(f"saved at {result_dir}/original/{filename}")


            # filename = img_path.split('/')[-1]#.strip('.jpg')
            # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/{logic_type}/{filename}", im)
            # print(f"saved at /home/sdt/worksapce/mlmv/liquid_amount/{p_point}_{coffee_type}_result/{logic_type}/{filename}")
            # # cv2.imwrite(f"/home/sdt/worksapce/mlmv/liquid_amount/p13_iced_result/original/{filename}", im)







        # cv2.imwrite('./hot_americano_result__1.jpg', original_image)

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
