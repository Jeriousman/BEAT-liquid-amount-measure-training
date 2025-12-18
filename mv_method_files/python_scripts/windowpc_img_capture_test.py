import subprocess
import time
import cv2
past = time.time()
subprocess.run("""
                    sshpass -p sdt_beat ssh sdt-beat@192.168.190.19 python z:\cam_test.py
                    """, shell=True)

# source /home/sdt/worksapce/mlmv/liquid_amount/venv/bin/python
future = time.time()

taken_time = future - past