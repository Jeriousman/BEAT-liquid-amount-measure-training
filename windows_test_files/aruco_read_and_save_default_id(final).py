import cv2
import numpy as np
import json
import logging
from datetime import datetime
import os
import glob
import argparse

# 명령행 인자 설정
parser = argparse.ArgumentParser(description="ArUco 마커 인식 및 오프셋 계산")
parser.add_argument("--p", type=int, required=True, help="탐색할 마커의 ID")
args = parser.parse_args()

# 로그 설정
log_filename = "markers_offset.log"
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%y-%m-%d %H:%M:%S"
)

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
            print(f"[WARN] 매핑된 마커가 없음")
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

def undistort_image(image_path, camera_matrix, dist_coeffs):
    """ 이미지 왜곡 보정 """
    image = cv2.imread(image_path)
    if image is None:
        logging.info(f"Failed to load image: {image_path}")
        exit()
    logging.info(f"Loaded image: {image_path}")

    image = cv2.flip(image, 1)
    h, w = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undistorted_image = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted_image

def detect_markers_1(image, camera_matrix, dist_coeffs, target_id, target_values):
    """ ArUco 마커 검출 및 위치 추정 """
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    corners, ids, _ = detector.detectMarkers(image)
    print("ids:", ids)
    if ids is None:
        logging.info("No markers detected.")
        return None

    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 0.05, camera_matrix, dist_coeffs)
    response = {}

    for i, marker_id in enumerate(ids.flatten()):
        if marker_id == target_id:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
            cv2.drawFrameAxes(image, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], 0.05)
            x, y, z = tvecs[i].flatten()
            rx, ry, rz = rvecs[i].flatten()

            # 기준값과의 차이 계산 (소수점 4자리 반올림)
            response = {
                f"{target_id}": {
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "z": round(z, 4),
                    "rx": round(rx, 4),
                    "ry": round(ry, 4),
                    "rz": round(rz, 4)
                }
            }

            logging.info(f"Detected marker {target_id}: {json.dumps(response, ensure_ascii=False)}")
            return response, image

    return None

def detect_markers_2(image, camera_matrix, dist_coeffs, target_id, target_values):
    """ ArUco 마커 검출 및 위치 추정 """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    marker_length = get_marker_size(args.p)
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
                f"{target_id}": {
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "z": round(z, 4),
                    "rx": round(rx, 4),
                    "ry": round(ry, 4),
                    "rz": round(rz, 4)
                }
            }

            logging.info(f"Detected marker {target_id}: {json.dumps(response, ensure_ascii=False)}")
            return response, image

    return None

def main():
    """ 전체 실행 흐름 """
    logging.info("Script started.")

    # p와 마커 id 매핑(args.p: 티칭점, p: 마커 id)
    p = map_marker_id(args.p)
    print("P 티칭점(args.p):", args.p)
    print("마커 ID(p):", p)
    markers_default_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/markers_default.json"
    # image_path = f"/home/sdt/Workspaces/vm_win10/win-folder-share/cenan/success_final/aruco_p_{args.p}.jpg"
    image_path = f"/home/sdt/Workspaces/vm_win10/win-folder-share/aruco_p_{args.p}.jpg"

    print("이미지 경로(image_path):", image_path)

    # 카메라 캘리브레이션 값
    CAMERA_MATRIX = np.array([[8.55352645e+02, 0.00000000e+00, 1.29269574e+03],
                               [0.00000000e+00, 8.57222351e+02, 8.80296310e+02],
                               [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
    DIST_COEFFS = np.array([[0.22624269, -0.25145457, -0.0013647, -0.00194021, 0.06567368]])

    # 실행 시간 측정 시작
    start_time = datetime.now()

    # 이미지 왜곡 보정
    undistorted_image = undistort_image(image_path, CAMERA_MATRIX, DIST_COEFFS)

    # 마커 검출 및 처리
    response, processed_image = detect_markers_2(undistorted_image, CAMERA_MATRIX, DIST_COEFFS, p, None) or (None, None)
    print("response:", response)

    # 실행 시간 기록
    elapsed_time = datetime.now() - start_time
    elapsed_seconds = round(elapsed_time.total_seconds(), 6)
    logging.info(f"Execution time: {elapsed_seconds} seconds")
    logging.info("Script execution completed.\n")

    # response를 markers_offset.log에 저장
    if response != None:
        try:
            # 로그 저장
            with open(log_filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(response, ensure_ascii=False) + "\n")
        except Exception as e:
            logging.info(f"Failed to write response to log file: {e}")

        updated_time = datetime.now().strftime("%y-%m-%d %H:%M:%S")

        try:
            # markers_default.json 불러오기
            if os.path.exists(markers_default_path):
                with open(markers_default_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        existing_data = json.loads(content)
                    else:
                        existing_data = {}  # 빈 파일이면 초기화
            else:
                existing_data = {}

            # response merge
            for _, value in response.items():
                value["id"] = str(p)
                value["Updated"] = updated_time
                existing_data[str(args.p)] = value

            # 정렬 함수 정의
            def sort_key_by_numeric(marker_key):
                return int(''.join(filter(str.isdigit, marker_key)))

            # 정렬 수행
            sorted_data = dict(sorted(existing_data.items(), key=lambda item: sort_key_by_numeric(item[0])))

            # 저장
            # print("저장할 내용:")
            # print(json.dumps(sorted_data, indent=2, ensure_ascii=False))
            
            with open(markers_default_path, "w", encoding="utf-8") as f:
                json.dump(sorted_data, f, ensure_ascii=False, indent=4)

            logging.info(f"파일 저장 완료: {markers_default_path}")

        except Exception as e:
            logging.info(f"❌ Failed to write to JSON: {e}")
            print(f"❌ 예외 발생: {e}")
        print("=> ✅ 기본값 저장 성공")

    else:
        print("=> ❌ 마커 기본값 저장 실패")

if __name__ == "__main__":
    main()