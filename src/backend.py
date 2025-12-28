import gtsam
import numpy as np
class VIOBackend:
    def __init__(self, intrinsic_matrix):
        #containers
        self.graph = gtsam.NonlinearFactorGraph() #Constraints
        self.initial_estimate = gtsam.Values() #Initial guesses
        self.results = gtsam.Values() #Optimized results

        #Noise models
        self.prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6]*6))
        self.odometry_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1]))
        self.pixel_noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
        
        self.K = intrinsic_matrix
        
        # ISAM2 optimizer
        self.isam = gtsam.ISAM2(gtsam.ISAM2Params())
        
        # Initialize with prior on the first pose
        init_pose = gtsam.Pose3()
        key = gtsam.symbol('x', 0)
        self.graph.add(gtsam.PriorFactorPose3(key, init_pose, self.prior_noise))
        self.initial_estimate.insert(key, init_pose)
        
        #Active features
        self.active_tracks = {}
        self.frame_count = 0
    
    def add_frame(self, relative_pose):
        prev_idx = self.frame_count
        curr_idx = self.frame_count + 1
        prev_key = gtsam.symbol('x', prev_idx)
        curr_key = gtsam.symbol('x', curr_idx)
        
        #Add odometry constrain to graph
        gtsam_pose = gtsam.Pose3(relative_pose)
        factor = gtsam.BetweenFactorPose3(
            prev_key, curr_key, gtsam_pose, self.odometry_noise)
        self.graph.add(factor)
        
        #Retrieve estimate for previous pose
        if self.results.exists(prev_key):
            prev_estimate = self.results.atPose3(prev_key)
        else:
            prev_estimate = self.initial_estimate.atPose3(prev_key)
        
        #Computer and insert current pose estimate from previous pose
        curr_estimate = prev_estimate.compose(gtsam_pose)
        self.initial_estimate.insert(curr_key, curr_estimate)
        
        #Optimize the graph and update frame count
        self.optimize()
        self.frame_count += 1
        
        
        return self.getCurrentPose()
    
    def add_vision_measurement(self, features):
        curr_idx = self.frame_count
        
        #Update Active Trackings
        seen_ids = set()
        for feat_id, coord in features:
            seen_ids.add(feat_id)
            if feat_id not in self.active_tracks:
                self.active_tracks[feat_id] = []
            self.active_tracks[feat_id].append((curr_idx, coord))
        
        #Remove lost tracks & add their histories as smart factors
        lost_ids = set(self.active_tracks.keys()) - seen_ids
        for lost_id in lost_ids:
            track_history = self.active_tracks[lost_id]
            if len(track_history) >= 2:
                self._add_smart_features(track_history)
            del self.active_tracks[lost_id]
            
    def _add_smart_features(self, track_history):
        smart_factor = gtsam.SmartProjectionPoseFactor3(self.pixel_noise, self.k)
        for (frame_idx, coord) in track_history:
            key = gtsam.symbol('x', frame_idx)
            smart_factor.add(gtsam.Point2(coord[0], coord[1]), key)
        self.graph.add(smart_factor)
        
            
                
    
    def optimize(self):
        self.isam.update(self.graph, self.initial_estimate)
        self.results = self.isam.calculateEstimate()
        self.graph.resize(0)
        self.initial_estimate.clear()
        
    def getCurrentPose(self):
        curr_key = gtsam.symbol('x', self.frame_count)
        return self.results.atPose3(curr_key)
    
    