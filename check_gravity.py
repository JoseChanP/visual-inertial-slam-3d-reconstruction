# Save this as check_gravity.py
from src import KittiDataset
import numpy as np

def check_gravity():
    dataset = KittiDataset() # Assuming '00' is hardcoded or default
    
    print("\n--- CHECKING IMU ALIGNMENT ---")
    
    # 1. Get raw values (processed by your current parse_imu)
    accel_readings = []
    for i in range(10):
        imu_data, _ = dataset.parse_imu(i)
        accel_readings.append(imu_data[:3])
    
    avg_accel = np.mean(accel_readings, axis=0)
    
    print(f"Average Accelerometer Reading (Camera Frame): {avg_accel}")
    
    # 2. Analyze
    # In Camera Frame:
    # X = Right
    # Y = Down  <-- Gravity pulls here
    # Z = Forward
    
    # An accelerometer measures the "Normal Force" (the floor pushing you UP).
    # Since "UP" is the negative Y direction, we EXPECT the Y-value to be ~ -9.81.
    
    print("\n--- DIAGNOSIS ---")
    x, y, z = avg_accel
    
    if abs(x) > 1.0:
        print(f"[BAD] X-axis has gravity ({x:.2f}). Is X pointing Down?")
    elif abs(z) > 1.0:
        print(f"[BAD] Z-axis has gravity ({z:.2f}). Is Z pointing Down?")
    else:
        print("[OK] Gravity is correctly NOT on X or Z.")
        
    if y < -9.0:
        print(f"[PERFECT] Y is approx -9.81. Your coordinate transformation is CORRECT.")
        print("Explanation: Camera Y is Down. Floor pushes UP (-Y). Sensor reads -9.81.")
    elif y > 9.0:
        print(f"[CRITICAL FAIL] Y is approx +9.81. Your Y-axis is INVERTED.")
        print("Fix: Remove the negative sign from 'ay' or 'az' in dataloader.py.")
    else:
        print(f"[BAD] Y is {y:.2f}. Where is gravity?")

if __name__ == "__main__":
    check_gravity()