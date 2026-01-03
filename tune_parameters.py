import numpy as np
import traceback
from src import KittiDataset, VisionFrontend, VIOBackend

# --- CONFIGURATION GRID ---
# Define the parameters you want to test
param_grid = {
    'pixel_sigma': [1.0, 3.0, 5.0],        # Trust in Vision (Lower = Stiff, Higher = Loose)
    'integ_sigma': [1e-4, 1e-3, 1e-2],     # Trust in IMU (Lower = Stiff, Higher = Loose)
    'min_pixel_dist': [3.0, 5.0, 10.0],    # Parallax requirement
    'bias_rw_sigma': [1e-4, 1e-3, 1e-2],
}

def calculate_ate(est, gt):
    """Calculate Absolute Trajectory Error (RMSE)"""
    if len(est) != len(gt): return np.inf
    errors = np.linalg.norm(est[:, :3, 3] - gt[:, :2], axis=1) # Simplified 2D check
    return np.sqrt(np.mean(errors**2))

def run_test(config):
    dataset = KittiDataset()
    intrinsic_matrix = dataset._load_calib(dataset.calib_path)
    poses = dataset._load_poses(dataset.poses_path)
    
    # Initialize with specific config
    frontend = VisionFrontend()
    backend = VIOBackend(intrinsic_matrix, config=config)
    
    est_traj = []
    gt_traj = []
    
    print(f"Testing Config: {config}")
    
    try:
        # Run shorter sequence (e.g., 100 frames) for speed
        for i in range(200): 
            sample = dataset[i]
            img_tensor = sample['image'].to(frontend.device)
            imu_data, dt = dataset.parse_imu(i)
            
            backend.process_imu(imu_data, dt)
            measurements = frontend.process_image(img_tensor)
            backend.add_vision_measurement(measurements)
            
            # This is where it usually crashes
            pose = backend.add_frame()
            est_traj.append(pose)
            
            # Get GT (x, z)
            gt_traj.append(np.array([poses[i][0, 3], poses[i][2, 3]]))

        # Calculate Error
        est_xyz = np.array([p[:3, 3] for p in est_traj])
        # Align start
        est_xyz = est_xyz - est_xyz[0]
        gt_xy = np.array(gt_traj)
        gt_xy = gt_xy - gt_xy[0]
        
        # Simple error check (compare X/Z distance)
        # Note: KITTI GT is X-Z plane, check your backend output axes
        final_error = np.linalg.norm(est_xyz[-1, [0,2]] - gt_xy[-1])
        
        return final_error

    except Exception as e:
        print(f"--> CRASHED: {e}")
        return float('inf')

def main():
    import itertools
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    results = []
    
    print(f"Starting Grid Search on {len(combinations)} combinations...")
    
    for i, config in enumerate(combinations):
        print(f"\n--- Run {i+1}/{len(combinations)} ---")
        error = run_test(config)
        print(f"Result: Error = {error:.4f}")
        results.append((error, config))
        
    # Sort by lowest error
    results.sort(key=lambda x: x[0])
    
    print("\n\nTOP 3 CONFIGURATIONS:")
    for res in results[:3]:
        print(f"Error: {res[0]:.4f} | Config: {res[1]}")

if __name__ == "__main__":
    main()