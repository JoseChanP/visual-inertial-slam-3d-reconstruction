import torch
import kornia.feature as KF

class VisionFrontend:
    def __init__(self, device='cuda'):
        self.device = device

        # Initialize SuperPoint feature extractor
        self.extractor = KF.DISK.from_pretrained('depth').to(self.device)
        self.num_features = 2048
        # Initialize LightGlue matcher
        self.lightglue = KF.LightGlue(
            features='disk',
        ).to(self.device)
        
        self.prev_ids = None
        self.next_id = 0
        self.prev_features = None
        self.frame_count = 0
        
    def process_image(self, img):
        self.frame_count += 1
        with torch.no_grad():
            features = self.extractor(img, self.num_features, pad_if_not_divisible=True)
            curr_keypoints = features[0].keypoints     
            curr_descriptors = features[0].descriptors
            
            feats_dict = {
                'keypoints': curr_keypoints[None],
                'descriptors': curr_descriptors[None],
                'image_size': torch.tensor(img.shape[-2:][::-1]).view(1,2).to(self.device)
            }       
            curr_ids = [-1] * len(curr_keypoints)
            propagated_count = 0
            
            if self.prev_features is not None:
                matches = self.lightglue({"image0": self.prev_features, "image1": feats_dict})
                match_indices = matches['matches'][0].cpu().long().numpy()
   
                for (prev_idx, curr_idx) in match_indices:
                    if prev_idx < len(self.prev_ids) and curr_idx < len(curr_ids):
                        curr_ids[curr_idx] = self.prev_ids[prev_idx]
                        propagated_count += 1
                        
            if self.frame_count % 20 == 0:
                print(f"[Frontend] Frame {self.frame_count}: Propagated {propagated_count} IDs")
                
            for i in range(len(curr_ids)):
                if curr_ids[i] == -1:
                    curr_ids[i] = self.next_id
                    self.next_id += 1
            measurements_dict = {}
            for i, kp in enumerate(curr_keypoints):
                measurements_dict[curr_ids[i]] = (float(kp[0]), float(kp[1]))
            self.prev_features = feats_dict
            self.prev_ids = curr_ids
            return measurements_dict
