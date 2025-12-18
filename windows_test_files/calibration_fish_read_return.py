import cv2
import numpy as np
import json
import logging
from datetime import datetime
import os
import glob
import argparse
# 로그 설정
log_filename = "markers_offset.log"
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(message)s"
)

p_point = 15
    # 카메라 캘리브레이션 값
CAMERA_MATRIX = np.array([[8.55352645e+02, 0.00000000e+00, 1.29269574e+03],
                        [0.00000000e+00, 8.57222351e+02, 8.80296310e+02],
                        [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
DIST_COEFFS = np.array([[0.22624269, -0.25145457, -0.0013647, -0.00194021, 0.06567368]])

def map_marker_id(p: int, mapping_path: str = "markers_id.json") -> int:
    """
    주어진 마커 ID를 JSON 파일 기준으로 매핑된 값으로 변환.
    매핑 실패 시 기존 값을 그대로 반환.
    """
    try:
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        mapped_value = mapping.get(str(p))
        if mapped_value is not None:
            return int(mapped_value)
        else:
            return None
    except Exception as e:
        print(f"[ERROR] 매핑 파일 로드 실패: {e}")
        return None

def get_marker_size(p: int, size_path: str = "markers_size.json") -> float:
    """
    주어진 마커 ID를 기준으로 JSON에서 marker_size 값을 반환.
    매핑 실패 시 -1.0 반환.
    """
    try:
        with open(size_path, "r", encoding="utf-8") as f:
            size_mapping = json.load(f)
        size_value = size_mapping.get(str(p))
        if size_value is not None:
            return float(size_value)
        else:
            return -1.0
    except Exception as e:
        return -1.0

def load_marker_data(filename, p):
    """ JSON 파일에서 특정 마커 ID의 기준 좌표 및 회전값 불러오기 """
    try:
        with open(filename, "r") as file:
            data = json.load(file)
        marker_data = data.get(str(p))
        if marker_data is None:
            logging.info(f"Error: ID {p}에 대한 데이터가 {filename}에 없습니다.")
            exit()
        return marker_data
    except Exception as e:
        logging.info(f"Error loading marker data: {e}")
        exit()

def undistort_image_cvt(image_path, camera_matrix, dist_coeffs):
    """ 이미지 왜곡 보정 """
    # 이미지 불러오기 (흑백으로)
    image = cv2.imread(image_path)
       
    if image is None:
        logging.info(f"Failed to load image: {image_path}")
        exit()
    #logging.info(f"Loaded image: {image_path}")
    image = cv2.flip(image, 1)
    # CLAHE 생략하고 밝기만 살짝 조절
    alpha = 1.2  # contrast (1.0 = no change)
    beta = 0    # brightness offset

    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    # 선명도 추가
    gauss = cv2.GaussianBlur(adjusted, (3, 3), 1.0)
    sharp = cv2.addWeighted(adjusted, 1.4, gauss, -0.4, 0)

    h, w = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undistorted_image = cv2.undistort(sharp, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted_image

def undistort_image_origin(image_path, camera_matrix, dist_coeffs):
    """ 이미지 왜곡 보정 """
    image = cv2.imread(image_path)
    if image is None:
        logging.info(f"Failed to load image: {image_path}")
        exit()
    #logging.info(f"Loaded image: {image_path}")
    image = cv2.flip(image, 0) # 0: 상하반전, 1: 좌우반전
    h, w = image.shape[:2]
    #new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    #undistorted_image = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)

    # 왜곡 계수를 무효화
    no_distortion = np.zeros((5, 1))  # 또는 (1, 5)
    # new_camera_matrix를 원본과 같게 설정
    new_camera_matrix = camera_matrix.copy()
    # 왜곡 제거 없이 undistort
    undistorted_image = cv2.undistort(image, camera_matrix, no_distortion, None, new_camera_matrix)

    return undistorted_image


def undistort_image_fish(image_path):
    """ 이미지 왜곡 보정 """
    image = cv2.imread(image_path)
    if image is None:
        logging.info(f"Failed to load image: {image_path}")
        exit()
    #logging.info(f"Loaded image: {image_path}")

    image = cv2.flip(image, 1)
    h, w = image.shape[:2]
    K = np.array([[6.91191473e+02, 0.00000000e+00, 1.02372476e+03],
        [0.00000000e+00, 6.91864996e+02, 6.97919448e+02],
        [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
    D = np.array([[ 0.34524958],
        [ 1.62241744],
        [-3.76526347],
        [ 2.55074432]])
    # 언디스토트 맵 계산
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=0.0)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2
    )
    undistorted_img = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)
    return undistorted_img, new_K

def undistort_image_same(image_path):
    """ 이미지 왜곡 보정 """
    image = cv2.imread(image_path)
    if image is None:
        logging.info(f"Failed to load image: {image_path}")
        exit()
    #logging.info(f"Loaded image: {image_path}")

    image = cv2.flip(image, 1)
    h, w = image.shape[:2]
    K = np.array([[6.91191473e+02, 0.00000000e+00, 1.02372476e+03],
        [0.00000000e+00, 6.91864996e+02, 6.97919448e+02],
        [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
    D = np.array([[ 0.34524958],
        [ 1.62241744],
        [-3.76526347],
        [ 2.55074432]])
    # 언디스토트 맵 계산
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=1.0)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2
    )
    undistorted_img = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)
    return undistorted_img, new_K


def detect_markers_1(image, camera_matrix, dist_coeffs, target_id, target_values):
    """ ArUco 마커 검출 및 위치 추정 """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    marker_length = get_marker_size(p_point)
    # print("marker_length", marker_length)

    # ArUco 마커 탐지
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    # 마커 탐지
    corners, ids, rejected = aruco_detector.detectMarkers(gray)

    # 탐지된 마커 그리기 및 좌표 계산
    if ids is not None:
        detected_ids_str = ", ID".join(str(id[0]) for id in ids)
        print(f"✅ 검출된 마커 ID: ID{detected_ids_str}")
        cv2.aruco.drawDetectedMarkers(image, corners, None)
        for i, corner in enumerate(corners):
            detected_id = ids[i][0]
            if detected_id != target_id:
                print(f"❌ 검출된 마커 ID{detected_id}와 매핑된 마커 ID{target_id}가 일치하지 않습니다.")
                continue  # target_id와 일치하지 않으면 skip
            print(f"✅ 검출된 마커 ID{detected_id}와 매핑된 마커 ID{target_id}가 일치합니다.")

            # 자세 계산
            success, rvec, tvec = cv2.solvePnP(
                np.array([
                    [-marker_length / 2, marker_length / 2, 0],
                    [marker_length / 2, marker_length / 2, 0],
                    [marker_length / 2, -marker_length / 2, 0],
                    [-marker_length / 2, -marker_length / 2, 0]
                ]),
                corner[0],
                camera_matrix,
                dist_coeffs
            )
            if success:
                # 좌표 출력 (y 축 반전)
                x, y, z = tvec[0][0], tvec[1][0], tvec[2][0]
                # print(f"[마커]\nID: {ids[i][0]}")
                print(f"검출된 ID{target_id} 마커의 좌표: x={x:.4f}, y={y:.4f}, z={z:.4f} (단위: mm)")
                # 회전값 출력 (rvec -> roll, pitch, yaw)
                rotation_matrix, _ = cv2.Rodrigues(rvec)
                sy = np.sqrt(rotation_matrix[0, 0]**2 + rotation_matrix[1, 0]**2)
                if sy > 1e-6:  # 정상적인 회전
                    roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
                    pitch = np.arctan2(-rotation_matrix[2, 0], sy)
                    yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
                else:  # 특이점 처리
                    roll = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
                    pitch = np.arctan2(-rotation_matrix[2, 0], sy)
                    yaw = 0
                rx = np.degrees(roll)
                ry = np.degrees(pitch)
                rz = np.degrees(yaw)
                print(f"검출된 ID{target_id} 마커의 회전값: rx={rx:.4f}, ry={ry:.4f}, rz={rz:.4f} (단위: °)")

            # 기준값과의 차이 계산 (소수점 4자리 반올림)
            response = { 
                    "delta_x": round(x - target_values["x"], 4),
                    "delta_y": round(y - target_values["y"], 4),
                    "delta_z": round(z - target_values["z"], 4),
                    "delta_rx": round(rx - target_values["rx"], 4),
                    "delta_ry": round(ry - target_values["ry"], 4),
                    "delta_rz": round(rz - target_values["rz"], 4)
                }  
            
            logging.info(f"{json.dumps(response, ensure_ascii=False)}")
            return response, image
    else:
        print(f"❌ 검출된 마커가 없습니다!")
    return None
def detect_markers_2(image, new_K, target_id, target_values):
    """ ArUco 마커 검출 및 위치 추정 """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    #marker_length = get_marker_size(p_point)
    marker_length = 20
    # print("marker_length", marker_length)

    # ArUco 마커 탐지
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    # 마커 탐지
    corners, ids, rejected = aruco_detector.detectMarkers(gray)

    # 탐지된 마커 그리기 및 좌표 계산
    if ids is not None:
        detected_ids_str = ", ID".join(str(id[0]) for id in ids)
        print(f"✅ 검출된 마커 ID: ID{detected_ids_str}")
        cv2.aruco.drawDetectedMarkers(image, corners, None)
        for i, corner in enumerate(corners):
            detected_id = ids[i][0]
            if detected_id != target_id:
                print(f"❌ 검출된 마커 ID{detected_id}와 매핑된 마커 ID{target_id}가 일치하지 않습니다.")
                continue  # target_id와 일치하지 않으면 skip
            print(f"✅ 검출된 마커 ID{detected_id}와 매핑된 마커 ID{target_id}가 일치합니다.")

            # 자세 계산
            success, rvec, tvec = cv2.solvePnP(
                np.array([
                    [-marker_length / 2, marker_length / 2, 0],
                    [marker_length / 2, marker_length / 2, 0],
                    [marker_length / 2, -marker_length / 2, 0],
                    [-marker_length / 2, -marker_length / 2, 0]
                ]),
                corner[0],
                new_K,
                np.zeros((4,1))
            )
            if success:
                # 좌표 출력 (y 축 반전)
                x, y, z = tvec[0][0], tvec[1][0], tvec[2][0]
                # print(f"[마커]\nID: {ids[i][0]}")
                print(f"검출된 ID{target_id} 마커의 좌표: x={x:.4f}, y={y:.4f}, z={z:.4f} (단위: mm)")
                # 회전값 출력 (rvec -> roll, pitch, yaw)
                rotation_matrix, _ = cv2.Rodrigues(rvec)
                sy = np.sqrt(rotation_matrix[0, 0]**2 + rotation_matrix[1, 0]**2)
                if sy > 1e-6:  # 정상적인 회전
                    roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
                    pitch = np.arctan2(-rotation_matrix[2, 0], sy)
                    yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
                else:  # 특이점 처리
                    roll = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
                    pitch = np.arctan2(-rotation_matrix[2, 0], sy)
                    yaw = 0
                rx = np.degrees(roll)
                ry = np.degrees(pitch)
                rz = np.degrees(yaw)
                print(f"검출된 ID{target_id} 마커의 회전값: rx={rx:.4f}, ry={ry:.4f}, rz={rz:.4f} (단위: °)")

            # 기준값과의 차이 계산 (소수점 4자리 반올림)
            response = {
                f"fisheye": {
                    "delta_x": round(x - target_values["x"], 4),
                    "delta_y": round(y - target_values["y"], 4),
                    "delta_z": round(z - target_values["z"], 4),
                    "delta_rx": round(rx - target_values["rx"], 4),
                    "delta_ry": round(ry - target_values["ry"], 4),
                    "delta_rz": round(rz - target_values["rz"], 4)
                }  
            }      

            logging.info(f"{json.dumps(response, ensure_ascii=False)}")
            return response, image
    else:
        print(f"❌ 검출된 마커가 없습니다!")
    return None

def main():
    print("P 티칭점:", p_point)
    p = map_marker_id(p_point) # 입력값(p: 마커id, p_point: 티칭점)
    if p:
        print("✅ 매핑된 마커 ID:", p)
    
        markers_default_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/markers_default.json"
        imgs_path = glob.glob("recalibration_test/*.jpg")
        print("img count: ", len(imgs_path))

        # 마커 기준 데이터 로드
        marker_data = load_marker_data(markers_default_path, p_point)
        print(f"P 티칭점에 매핑된 마커의 정보: {marker_data}" )
        logging.info(f"start time: {datetime.now()} ")

        for image_path in imgs_path:
            # 실행 시간 측정 시작
            start_time = datetime.now()
            # 이미지 왜곡 보정
            # undistorted_image_fish, new_K = undistort_image_fish(image_path)
            # cv2.imwrite(f"./recalibration_test/fish_{image_path.split(':')[-1]}",undistorted_image_fish)

            undistorted_image_origin = undistort_image_origin(image_path, CAMERA_MATRIX, DIST_COEFFS)
            #cv2.imwrite(f"./recalibration_test/origin_{image_path.split(':')[-1]}",undistorted_image_origin)
            #undistorted_image_cvt = undistort_image_cvt(image_path, CAMERA_MATRIX, DIST_COEFFS)
            #cv2.imwrite(f"./recalibration_test/cvt_{image_path.split(':')[-1]}",undistorted_image_cvt)

            # crop_point =  [0.6,0.74,0.5,0.65]
            # origin_w, origin_y = undistorted_image_origin.shape[0], undistorted_image_origin.shape[1]
            # x_1 = int(origin_w * crop_point[0])
            # x_2 = int(origin_w * crop_point[1])
            # y_1 = int(origin_y * crop_point[2])
            # y_2 = int(origin_y * crop_point[3])

            #crop_img_origin = undistorted_image_origin[y_1:y_2, x_1:x_2]
            cv2.imwrite(f"./recalibration_test/crop_origin_{image_path.split(':')[-1]}",undistorted_image_origin)
            
            #crop_img_cvt = undistorted_image_cvt[y_1:y_2, x_1:x_2]
            #cv2.imwrite(f"./recalibration_test/crop_cvt_{image_path.split(':')[-1]}",crop_img_cvt)

            # 마커 검출 및 처리
            #response_cvt, processed_image_cvt = detect_markers_1(crop_img_cvt, CAMERA_MATRIX, DIST_COEFFS, p, marker_data) or (None, None)
            response_ori, processed_image_ori = detect_markers_1(undistorted_image_origin, CAMERA_MATRIX, DIST_COEFFS, p, marker_data) or (None, None)
            #response_fish, processed_image_fish = detect_markers_2(undistorted_image_fish, new_K, p, marker_data) or (None, None)
            #print(f"=> P{p_point} 티칭점에 매핑된 ID{p} 마커의 Offset 좌표값(response):", response)

            # 실행 시간 기록
            elapsed_time = datetime.now() - start_time
            elapsed_seconds = round(elapsed_time.total_seconds(), 6)
            #logging.info(f"Execution time: {elapsed_seconds} seconds")
        

    else:
        print("❌ 매핑된 마커가 없습니다.")

if __name__ == "__main__":
    main()