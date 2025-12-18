# 체스보드 이미지 불러와서 캘리브레이션 파라미터 추출, 테스트 이미지에 적용한 결과 확인 
import cv2
import numpy as np
import glob
import traceback

try:
    # 체스보드 정보
    CHECKERBOARD = (7, 5)  # 내부 코너 개수
    square_size = 0.029  # 체스보드 한 칸의 실제 크기 (예: 2.5cm = 0.025m)

    # 캘리브레이션용 이미지 로드
    images = glob.glob("chessboard_images/*.jpg")  # 체스보드 이미지 경로

    objp = np.zeros((1, CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
    objp[0,:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1,2)
    objp *= square_size

    objpoints = []  # 3D points
    imgpoints = []  # 2D points

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD,
                                                cv2.CALIB_CB_ADAPTIVE_THRESH + 
                                                cv2.CALIB_CB_FAST_CHECK + 
                                                cv2.CALIB_CB_NORMALIZE_IMAGE)

        if ret:
            cv2.cornerSubPix(gray, corners, (3,3), (-1,-1),
                            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            objpoints.append(objp)
            imgpoints.append(corners)

    img_shape = gray.shape[::-1]

    # 캘리브레이션 수행
    K = np.zeros((3, 3))
    D = np.zeros((4, 1))
    rvecs = []
    tvecs = []

    ret, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints, imgpoints, img_shape,
        K, D, rvecs, tvecs,
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC +
        cv2.fisheye.CALIB_CHECK_COND +
        cv2.fisheye.CALIB_FIX_SKEW,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    )

    print("K =", K)
    print("D =", D)
    '''
    K = [[6.91191473e+02 0.00000000e+00 1.02372476e+03]
    [0.00000000e+00 6.91864996e+02 6.97919448e+02]
    [0.00000000e+00 0.00000000e+00 1.00000000e+00]]
    D = [[ 0.34524958]
    [ 1.62241744]
    [-3.76526347]
    [ 2.55074432]]
    '''
    # 저장
    #np.savez("fisheye_calib.npz", K=K, D=D)

    # 이미지 불러오기
    img_path = "cal_test.jpg"
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # 언디스토트 맵 계산
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=0.0)

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2
    )

    undistorted_img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(f'cal_test_chng_3.jpg', undistorted_img)

except:
    print(traceback.format_exc())