
import cv2
import traceback
import glob
try:
    cam_list = glob.glob("/dev/v4l/by-path/*")
    for idx, camera in enumerate(cam_list):
        cap = cv2.VideoCapture(camera)
        # 카메라 연결 확인
        if not cap.isOpened():
            print(f"#{idx}, {camera}: Failed ")
        else:
            print(f"#{idx}, {camera}: Success!")
            success, frame = cap.read()
            cv2.imwrite(f'./cam_{idx}.jpg',frame)

except:
    print(traceback.format_exc())



# cap = cv2.VideoCapture(0)



# cap.isOpened()
# ret, frame = cap.read()
# ret
# frame


# import cv2

# def find_available_cameras(max_index=10):
#     available_cameras = []

#     for index in range(max_index):
#         cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # Windows에서는 CAP_DSHOW, Linux/Mac은 생략 가능
#         if cap is not None and cap.isOpened():
#             print(f"Camera found at index {index}")
#             available_cameras.append(index)
#             cap.release()
#         else:
#             print(f"No camera at index {index}")
#     return available_cameras

# if __name__ == "__main__":
#     cameras = find_available_cameras()
#     print("Available camera indices:", cameras)