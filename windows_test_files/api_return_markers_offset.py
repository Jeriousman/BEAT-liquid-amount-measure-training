import requests
import json
import time

url = "http://192.168.190.84:6543/api/v1/ml_service/robot_reset"

data4 = json.dumps({
  "DEVICE_ID": "0001",
  "PARAMETER_01": "4",
  #"PARAMETER_02": "20",
})


headers = {
    "Content-Type": "application/json"
    # "x-ext-authz": "disallow"
}
start_time = time.time()
response4 = requests.post(f"{url}", headers=headers, data=data4)
end_time = time.time()
print(response4.text, flush=True)
print(f"API 처리 시간: {end_time - start_time:.2f}")