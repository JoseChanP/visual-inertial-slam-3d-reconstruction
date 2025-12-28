import numpy as np
import cv2
import os
import torch
from torch.utils.data import Dataset
from datetime import datetime

from IsaacLab.source.isaaclab.isaaclab.sensors.imu import imu_data

class KittiDataset(Dataset):
    def __init__(self, data_path, seq):
        self.seq_path = os.path.join(data_path, seq)
        self.image_path = os.path.join(self.seq_path, 'image_2')
        self.calib_path = os.path.join(self.seq_path, 'calib.txt')
        self.poses_path = os.path.join(self.seq_path, 'poses.txt')
        
        self.images = sorted(os.listdir(self.image_path))

        self.K = self._load_calib(self.calib_path)
        self.poses = self._load_poses(self.poses_path)
        
        with open(os.path.join(self.seq_path, 'oxts', 'timestamps.txt'), 'r') as f:
            self.times = f.readlines()
         
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_file = os.path.join(self.image_path, self.images[idx])
        img = cv2.imread(img_file)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img).flaot() / 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        sample = {
            'image': img_tensor,
            'K': torch.from_numpy(self.K),
            'pose': torch.from_numpy(self.poses[idx]),
            'idx': idx
        }
        return sample
    
    def _load_calib(self, file_path):
        with open(file_path, 'r') as f:
            lines = f.readlines()
            line_p2 = lines[2].strip().split()
            params = np.array(line_p2[1:], dtype=np.float32).reshape(3, 4)
            K = params[:, :3]
        return K

    def _load_poses(self, filepath):
        poses = []
        with open(filepath, 'r') as f:
            lines = f.readlines()
            for line in lines:
                T = np.array(line.strip().split(), dtype=np.float32).reshape(3, 4)
                poses.append(T)
    
        return poses
    
    def _parse_time(self, line):
        line = line.strip()
        date, nano = line.split('.')
        micro = int(nano[:6])
        time_stamp = f"{date}.{micro}"
        dt_obj = datetime.strptime(time_stamp, '%Y-%m-%d %H:%M:%S.%f')
        return dt_obj

    def parse_imu(self, idx):
        oxts_file = os.path.join(self.seq_path, 'oxts', f"{idx:010d}.txt")
        with open(oxts_file, 'r') as f:
            line = f.readline().split()
            data = [float(val) for val in line]
            accel_data = np.array([
                data[11], data[12], data[13]
            ])
            
            gyro_data = np.array([
                data[17], data[18], data[19]
            ])

        
        if idx < len(self.times) - 1:
            t_curr = self._parse_time(self.times[idx])
            t_next = self._parse_time(self.times[idx + 1])
            dt = (t_next - t_curr)
        else:
            dt = 0.1
        return accel_data, gyro_data, dt
        
        
