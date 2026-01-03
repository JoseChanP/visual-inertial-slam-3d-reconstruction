from src import KittiDataset, VisionFrontend, VIOBackend
import numpy as np
import matplotlib.pyplot as plt



def main():
    
    trajectory_est = []
    trajectory_gt = []
    
    dataset = KittiDataset()
    intrinsic_matrix = dataset._load_calib(dataset.calib_path)
    poses = dataset._load_poses(dataset.poses_path)
    print(dataset.image_path)

    param_grid = {
    'pixel_sigma': [1.0],        # Trust in Vision (Lower = Stiff, Higher = Loose)
    'integ_sigma': [1e-4],     # Trust in IMU (Lower = Stiff, Higher = Loose)
    'min_pixel_dist': [5.0],    # Parallax requirement
    'bias_rw_sigma': [1e-3],
}
    frontend = VisionFrontend()
    backend = VIOBackend(intrinsic_matrix)
    print("Starting VIO processing...")
    for i in range(len(dataset)):
        print(f"Processing frame {i+1}/{len(dataset)}")
        sample = dataset[i]
        img_tensor = sample['image'].to(frontend.device)
        imu_data, dt = dataset.parse_imu(i)
        backend.process_imu(imu_data, dt)
        
        measurements = frontend.process_image(img_tensor)
        backend.add_vision_measurement(measurements)
        current_pose = backend.add_frame()
        
        current_error = backend.isam.getFactorsUnsafe().error(backend.results)
        print(f"Current pose error: {current_error:.4f}")
        trajectory_est.append(current_pose)
        trajectory_gt.append((poses[i][0, 3], poses[i][2, 3]))

    print("VIO processing completed.")
    trajectory_est = np.array(trajectory_est)
    trajectory_gt = np.array(trajectory_gt)
    trajectory_est = trajectory_est - trajectory_est[0]
    trajectory_gt = trajectory_gt - trajectory_gt[0]
    
    plt.figure(figsize=(10, 10))
    plt.plot(trajectory_est[:, 0], trajectory_est[:, 1], label='Estimated')
    plt.plot(trajectory_gt[:, 0], trajectory_gt[:, 1], label='Ground Truth')
    plt.axis('equal' )
    plt.legend()
    plt.show()
    
if __name__ == "__main__":
    main()