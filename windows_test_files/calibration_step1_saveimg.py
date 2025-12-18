import cv2
import os

# 저장 폴더 생성
save_folder = "chessboard_images"
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# 카메라 초기화
cap = cv2.VideoCapture(0)  # 0번 카메라를 사용 (필요시 다른 번호로 변경)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()
now_datetime = datetime.datetime.now()
img_time = now_datetime.strftime("%H%M%S")    
ret, frame = cap.read()
if not ret:
    print("카메라 프레임을 읽을 수 없습니다.")

image_path = os.path.join(save_folder, f"chessboard_{img_time:03d}.jpg")
cv2.imwrite(image_path, frame)
print(f"이미지 저장: {image_path}")


# 자원 해제
cap.release()