import cv2
import apriltag
import numpy as np
import glob
import traceback 
import os


try:
    print("start!")
    # --- 카메라 파라미터 적용 ---
    CAMERA_MATRIX = np.array([
        [8.55352645e+02, 0.00000000e+00, 1.29269574e+03],
        [0.00000000e+00, 8.57222351e+02, 8.80296310e+02],
        [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
    ])
    DIST_COEFFS = np.array([[0.22624269, -0.25145457, -0.0013647, -0.00194021, 0.06567368]])

    # fx, fy, cx, cy 추출
    fx = CAMERA_MATRIX[0, 0]
    fy = CAMERA_MATRIX[1, 1]
    cx = CAMERA_MATRIX[0, 2]
    cy = CAMERA_MATRIX[1, 2]
    camera_params = (fx, fy, cx, cy)

    # 마커 크기 (단위: 미터)
    tag_size = 0.012  # 예: 5cm

    # AprilTag 탐지기 초기화
    options = apriltag.DetectorOptions(families='tag16h5')
    detector = apriltag.Detector(options)

    # 이미지 폴더 내 모든 .jpg 파일 처리
    image_dir = "images/*.jpg"
    image_paths = glob.glob(image_dir)
    print(image_paths)

    for path in image_paths:
        image = cv2.imread(path)
        crop_point = [0.4,0.9,0.4,0.75]
        origin_w, origin_y = image.shape[0], image.shape[1]
        x_1 = int(origin_w * crop_point[0])
        x_2 = int(origin_w * crop_point[1])
        y_1 = int(origin_y * crop_point[2])
        y_2 = int(origin_y * crop_point[3])

        image_crop = image[y_1:y_2, x_1:x_2]
        cv2.imwrite(f"./april_crop_{path.split(':')[-1]}.jpg",image_crop)
        image_crop = cv2.flip(image_crop, 1)
        
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)

        detections = detector.detect(gray)
        print(f"\n{os.path.basename(path)}: {len(detections)}개 태그 감지됨")

        for i, det in enumerate(detections):
            print(f"  ▶ Tag ID: {det.tag_id}")
            # 경계점 가져오기 (float → int 변환)
            corners = det.corners.astype(np.int32).reshape((-1, 1, 2))  # shape: (4, 1, 2)

            # 테두리 그리기
            cv2.polylines(image_crop, [corners], isClosed=True, color=(0, 255, 0), thickness=2)

            # ID 표시 (center 기준)
            cX, cY = int(det.center[0]), int(det.center[1])
            cv2.putText(image_crop, f"ID: {det.tag_id}", (cX - 20, cY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imwrite(f"./april_tag_{path.split(':')[-1]}.jpg", image_crop)

            # 자세 추정
            pose, e0, e1 = detector.detection_pose(det, camera_params, tag_size)
            tvec = pose[:3, 3]
            rmat = pose[:3, :3]

            # 회전 행렬 → 오일러 각 변환 (Yaw, Pitch, Roll)
            angles_rad = cv2.RQDecomp3x3(rmat)[0]
            angles_deg = [round(a, 2) for a in np.degrees(angles_rad)]
            response = { 
                        "delta_x": round(tvec[0], 4),
                        "delta_y": round(tvec[1], 4),
                        "delta_z": round(tvec[2], 4),
                        "delta_rx": round(angles_deg[1], 4),
                        "delta_ry": round(angles_deg[0], 4),
                        "delta_rz": round(angles_deg[2], 4)
                    }  

            print(response)
            #print(f"    위치 tvec (m): x={tvec[0]:.3f}, y={tvec[1]:.3f}, z={tvec[2]:.3f}")
            #print(f"    회전 각도 (deg): yaw={angles_deg[1]}, pitch={angles_deg[0]}, roll={angles_deg[2]}")
except:
    print(traceback.format_exc())