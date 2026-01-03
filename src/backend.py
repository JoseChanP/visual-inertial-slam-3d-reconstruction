import gtsam
import numpy as np
class VIOBackend:
    def __init__(self, intrinsic_matrix, config={}):
        
        
        #Extract params with defualts
        pixel_sigma = config.get('pixel_sigma', 3.0)
        integ_sigma = config.get('integ_sigma', 1e-3)
        accel_bias_rw_sigma = config.get('bias_rw_sigma', 1e-3)
        self.min_pixel_dist = config.get('min_pixel_dist', 3.0)
        
        #containers
        self.graph = gtsam.NonlinearFactorGraph() #Constraints
        self.initial_estimate = gtsam.Values() #Initial guesses
        self.results = gtsam.Values() #Optimized results

        #Noise models
        self.prior_pose_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-2]*6))
        self.prior_vel_noise = gtsam.noiseModel.Isotropic.Sigma(3, 1e-3)
        self.prior_bias_noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-3)
        self.pixel_noise = gtsam.noiseModel.Isotropic.Sigma(2, pixel_sigma)
        self.zero_vel_noise = gtsam.noiseModel.Isotropic.Sigma(3, 1e-4)
        
        fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
        cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]
        self.K = gtsam.Cal3_S2(fx, fy, 0.0, cx, cy)
        
        # ISAM2 optimizer
        params = gtsam.ISAM2Params()
        params.setFactorization("QR")
        self.isam = gtsam.ISAM2(params)
        
        #Active features
        self.active_tracks = {}
        self.frame_count = 0
        
        self.factors_added_this_step = 0
        self.max_dist_seen = 0.0
        self.sample_track_coords = None
        
        #IMU params
        self.imu_params = gtsam.PreintegrationParams.MakeSharedU(9.81)
        self.imu_params.n_gravity = np.array([0, 9.81, 0])
        
        accel_noise_sigma = 0.1
        gyro_noise_sigma = 0.001
        gyro_bias_rw_sigma = 0.0001
        
        #set noise covariances
        self.imu_params.setAccelerometerCovariance(np.identity(3) * accel_noise_sigma**2)
        self.imu_params.setGyroscopeCovariance(np.identity(3) * gyro_noise_sigma**2)
        self.imu_params.setIntegrationCovariance(np.identity(3) * integ_sigma)
        
        self.bias_rw_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([accel_bias_rw_sigma, accel_bias_rw_sigma, accel_bias_rw_sigma,
                                                                      gyro_bias_rw_sigma, gyro_bias_rw_sigma, gyro_bias_rw_sigma]))
        # Initialize with prior on the first pose
        init_pose = gtsam.Pose3()
        self.graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', 0), init_pose, self.prior_pose_noise))
        self.initial_estimate.insert(gtsam.symbol('x', 0), init_pose)
        
        #Initialize with prior on velocity
        init_vel = np.array([0, 0, 0])
        self.graph.add(gtsam.PriorFactorVector(gtsam.symbol('v', 0), init_vel, self.prior_vel_noise))
        self.initial_estimate.insert(gtsam.symbol('v', 0), init_vel)
        
        #Initialize with prior on bias
        initial_bias = gtsam.imuBias.ConstantBias(np.array([0, -2.3, 0]), np.zeros(3))
        self.graph.add(gtsam.PriorFactorConstantBias(gtsam.symbol('b', 0), initial_bias, self.prior_bias_noise))
        self.initial_estimate.insert(gtsam.symbol('b', 0), initial_bias)
        
        #Previous state trackings
        self.prev_state = gtsam.NavState(init_pose, init_vel)
        self.prev_bias = initial_bias
        
        #Initialize preintegrated IMU measurements
        self.preintegrated_imu = gtsam.PreintegratedImuMeasurements(self.imu_params, initial_bias)
        
        
    def process_imu(self, imu_data, dt):
        acc = imu_data[0:3]
        gyro = imu_data[3:6]
        self.preintegrated_imu.integrateMeasurement(acc, gyro, dt)
        
    def add_frame(self ):
        self.vup_added = False        
        prev_idx = self.frame_count
        curr_idx = self.frame_count + 1
        
        #Previous data
        prev_pose_key = gtsam.symbol('x', prev_idx)
        prev_vel_key = gtsam.symbol('v', prev_idx)
        prev_bias_key = gtsam.symbol('b', prev_idx)
        #Curr data
        curr_pose_key = gtsam.symbol('x', curr_idx)
        curr_vel_key = gtsam.symbol('v', curr_idx)
        curr_bias_key = gtsam.symbol('b', curr_idx)
          
        #Add IMU factor to graph
        imu_factor = gtsam.ImuFactor(prev_pose_key, prev_vel_key, curr_pose_key, curr_vel_key, prev_bias_key, self.preintegrated_imu)
        self.graph.add(imu_factor)
        
        
        #Add bias evolution as a between factor
        self.graph.add(gtsam.BetweenFactorConstantBias(
            prev_bias_key, curr_bias_key, gtsam.imuBias.ConstantBias(), self.bias_rw_noise))
        
        #Insert new values
        predicted_state = self.preintegrated_imu.predict(self.prev_state, self.prev_bias)
        self.initial_estimate.insert(curr_pose_key, predicted_state.pose())
        self.initial_estimate.insert(curr_vel_key, predicted_state.velocity())
        self.initial_estimate.insert(curr_bias_key, self.prev_bias)

        #Optimize the graph and update frame count
        self.optimize()
        self.frame_count += 1
        self.factors_added_this_step = 0
        

        if self.results.exists(curr_bias_key):
            new_bias = self.results.atConstantBias(curr_bias_key)
            new_pose = self.results.atPose3(curr_pose_key)
            new_vel = self.results.atVector(curr_vel_key)
        else:
            new_bias = self.prev_bias
            new_pose = predicted_state.pose()
            new_vel = predicted_state.velocity()
        self.prev_state = gtsam.NavState(new_pose, new_vel)
        self.prev_bias = new_bias
        
        self.preintegrated_imu.resetIntegrationAndSetBias(new_bias)
        
        return new_pose.matrix()
    
    def add_vision_measurement(self, features):
        """
        Docstring for add_vision_measurement
        
        :param self: Description
        :param features: Dict{id: (u, v)}
        """
        curr_idx = self.frame_count
        
        #Update Active Trackings
        seen_ids = set()
        for feat_id, coord in features.items():
            seen_ids.add(feat_id)
            if feat_id not in self.active_tracks:
                self.active_tracks[feat_id] = []
            self.active_tracks[feat_id].append((curr_idx, coord))
            
        total_dist = 0.0
        count = 0
        
        for track in self.active_tracks.values():
            if len(track) > 1:
                start = np.array(track[0][1])
                end = np.array(track[-1][1])
                dist = np.linalg.norm(end - start)
                count += 1
        avg_dist = total_dist / count if count > 0 else 999.0
        
        if avg_dist < 1.0 and count > 10:
            vel_key = gtsam.symbol('v', curr_idx)
            self.graph.add(gtsam.PriorFactorVector(vel_key, np.array([0,0,0]), self.zero_vel_noise))
            self.zvup_added = True
            
        #Remove lost tracks & add their histories as smart factors
        lost_ids = set(self.active_tracks.keys()) - seen_ids
        for lost_id in lost_ids:
            track_history = self.active_tracks[lost_id]
            if len(track_history) >= 5:
                self._process_smart_factor(track_history)
            del self.active_tracks[lost_id]
            
        for feat_id in seen_ids:
            track_history = self.active_tracks[feat_id]
            if len(track_history) > 15: 
                
                self._process_smart_factor(track_history)

                last_obs = track_history[-1]
                self.active_tracks[feat_id] = [last_obs]
            
    def _process_smart_factor(self, track):
        start = np.array(track[0][1])
        end = np.array(track[-1][1])
        dist = np.linalg.norm(end - start)
        
        self.max_dist_seen = max(self.max_dist_seen, dist)
        if dist > self.min_pixel_dist:
            self._add_smart_features(track)
            
            
    def _add_smart_features(self, track_history):
        """
        Docstring for _add_smart_features
        
        :param self: Description
        :param track_history: 
        """
        
        params = gtsam.SmartProjectionParams()
        params.setLinearizationMode(gtsam.LinearizationMode.JACOBIAN_Q)
        params.setDegeneracyMode(gtsam.DegeneracyMode.ZERO_ON_DEGENERACY)
        params.setRankTolerance(1e-2)

        smart_factor = gtsam.SmartProjectionPose3Factor(self.pixel_noise, self.K, params)
        for (frame_idx, coord) in track_history:
            key = gtsam.symbol('x', frame_idx)
            smart_factor.add(gtsam.Point2(coord[0], coord[1]), key)
        self.graph.add(smart_factor)
        self.factors_added_this_step += 1
        
    def optimize(self):
        self.isam.update(self.graph, self.initial_estimate)
        self.results = self.isam.calculateEstimate()
        
        try:
            err = self.graph.error(self.results)
            if self.frame_count % 20 == 0:
                status = "STATIONARY (ZVUP)" if self.zvup_added else "MOVING"
                print(f"[Backend] Frame {self.frame_count} | Status: {status} | Factors Added: {self.factors_added_this_step} | Graph Error: {err:.2f}")
        except Exception as e:
            print(f"Diag Error: {e}")

        self.graph.resize(0)
        self.initial_estimate.clear()
        
    def getCurrentPose(self):
        curr_key = gtsam.symbol('x', self.frame_count)
        return self.results.atPose3(curr_key)
    
    