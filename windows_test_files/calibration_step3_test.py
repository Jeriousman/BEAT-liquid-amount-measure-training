import cv2
import numpy as np
import glob
#img_path = "cal_test.jpg"
img_path = "/home/sdt/Workspaces/vm_win10/win-folder-share/beat-cam-server/images/2025-07-17 16:50:13.219246.jpg"

def undistort_image(image_path, camera_matrix, dist_coeffs):
    """ 이미지 왜곡 보정 """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        exit()
    print(f"Loaded image: {image_path}")

    #image = cv2.flip(image, 1)
    h, w = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undistorted_image = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)

    # # 왜곡 계수를 무효화
    # no_distortion = np.zeros((5, 1))  # 또는 (1, 5)
    # # new_camera_matrix를 원본과 같게 설정
    # new_camera_matrix = camera_matrix.copy()
    # # 왜곡 제거 없이 undistort
    # undistorted_image = cv2.undistort(image, camera_matrix, no_distortion, None, new_camera_matrix)

    return undistorted_image



########## test by dykim #######
CAMERA_MATRIX = np.array([[8.55352645e+02, 0.00000000e+00, 1.29269574e+03],
                                [0.00000000e+00, 8.57222351e+02, 8.80296310e+02],
                                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
DIST_COEFFS = np.array([[0.22624269, -0.25145457, -0.0013647, -0.00194021, 0.06567368]])

# CAMERA_MATRIX = np.array([[6.85219529e+02, 0.00000000e+00, 1.02926919e+03],
#                             [0.00000000e+00, 6.86324266e+02, 7.03281596e+02],
#                             [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])
# DIST_COEFFS = np.array([[ 0.2279437,  -0.20781434,  0.00292614,  0.00381114,  0.0098272 ]])

compare_image = undistort_image(img_path, CAMERA_MATRIX, DIST_COEFFS)
cv2.imwrite(f'cal_test_chng_2.jpg', compare_image)
           