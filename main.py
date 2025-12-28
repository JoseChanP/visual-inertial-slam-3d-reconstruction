from src import KittiDataset, VisionFrontend, VIOBackend
import numpy as np
import gtsam




def main():
    dataset = KittiDataset('Dataset/Sequences/00')
    intrinsic_matrix = dataset._load_calib(dataset.calib_path)

    frontend = VisionFrontend()
    backend = VIOBackend(intrinsic_matrix)
    
    for i in range(len(dataset) - 1):
        
        #Integrate IMU data
        accel_data, gyro_data, dt = dataset.parse_imu(i)
        
        pim = gtsam.PreIntegratedImu
        
        
        
        #Integrate visual data                            
        prev_imag = dataset.__getitem__(i)['image'].squeeze().numpy()
        curr_imag = dataset.__getitem__(i + 1)['image'].squeeze().numpy()
        
        points1, points2 = frontend.extract_and_match(prev_imag, curr_imag, intrinsic_matrix)

        
        #Assign ids to tracks
        features = []
        for pt1, pt2 in zip(points1, points2):
            features.append({
                'prev_pt': pt1.cpu().numpy(),
                'curr_pt': pt2.cpu().numpy()
            })
        backend.add_vision_measurement(features)
        