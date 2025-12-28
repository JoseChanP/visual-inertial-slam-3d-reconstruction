import torch
from kornia.feature import LightGlue, SuperPoint

class VisionFrontend:
    def __init__(self, device='cuda'):
        self.device = device

        # Initialize SuperPoint feature extractor
        self.superpoint = SuperPoint(
            nms_radius=3,
            keypoint_threshold=0.005,
            max_keypoints=2048
        ).to(self.device)

        # Initialize LightGlue matcher
        self.lightglue = LightGlue(
            features='superpoint',
        ).to(self.device)
        
    def extract_and_match(self, img1, img2):
        with torch.no_grad():
            # Extract features from both images
            feats1 = self.superpoint(img1)
            feats2 = self.superpoint(img2)

            # Match features using LightGlue
            matches = self.lightglue(feats1, feats2)
            indices = matches['matches']
            return feats1['keypoints'][0][indices[..., 0]], feats2['keypoints'][0][indices[..., 1]]