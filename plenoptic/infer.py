"""End-to-end inference: raw captures -> ISP -> P-Stereo -> point cloud."""

import torch

from .config.system import PStereoConfig
from .model.p_stereo import PStereo
from .isp.pipeline import ISPPipeline
from .geometry.disparity import disparity_to_depth
from .geometry.pointcloud import depth_to_pointcloud, merge_pointclouds


class PlenopticInferencePipeline:
    """Complete inference pipeline from raw sensor captures to merged point cloud."""

    def __init__(
        self,
        checkpoint_path: str = None,
        cfg: PStereoConfig = None,
        isp: ISPPipeline = None,
        device: str = "cuda",
        focal_length: float = 1000.0,
        baseline: float = 0.1,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.cfg = cfg or PStereoConfig()
        self.isp = isp or ISPPipeline()
        self.focal_length = focal_length
        self.baseline = baseline

        self.model = PStereo(self.cfg).to(self.device)
        self.model.eval()

        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model"])

    def process_raw(
        self,
        raw_left: torch.Tensor,
        raw_right: torch.Tensor,
        polar_left: torch.Tensor = None,
        polar_right: torch.Tensor = None,
        ir_left: torch.Tensor = None,
        ir_right: torch.Tensor = None,
        hdr_exposures_left: torch.Tensor = None,
        hdr_exposures_right: torch.Tensor = None,
        exposure_times: torch.Tensor = None,
    ) -> dict:
        """Run ISP on raw captures.

        Returns:
            dict with processed "left_rgb_polar", "right_rgb_polar", "left_ir", "right_ir"
        """
        # Process left
        left_result = self.isp(
            raw_left,
            polar_images=polar_left,
            hdr_exposures=hdr_exposures_left,
            exposure_times=exposure_times,
        )
        # Process right
        right_result = self.isp(
            raw_right,
            polar_images=polar_right,
            hdr_exposures=hdr_exposures_right,
            exposure_times=exposure_times,
        )

        # Build model inputs
        left_rgb = left_result.get("hdr", left_result["rgb"])
        right_rgb = right_result.get("hdr", right_result["rgb"])

        left_parts = [left_rgb]
        right_parts = [right_rgb]

        if "aolp" in left_result:
            left_parts.extend([left_result["aolp"], left_result["dolp"]])
            right_parts.extend([right_result["aolp"], right_result["dolp"]])
        else:
            B, _, H, W = left_rgb.shape
            pad = torch.zeros(B, 2, H, W, device=left_rgb.device)
            left_parts.append(pad)
            right_parts.append(pad)

        return {
            "left_rgb_polar": torch.cat(left_parts, dim=1),
            "right_rgb_polar": torch.cat(right_parts, dim=1),
            "left_ir": ir_left,
            "right_ir": ir_right,
        }

    @torch.no_grad()
    def predict_disparity(self, inputs: dict) -> torch.Tensor:
        """Run P-Stereo model.

        Returns:
            (B, 1, H, W) disparity map
        """
        for k, v in inputs.items():
            if v is not None:
                inputs[k] = v.to(self.device)

        output = self.model(
            left_rgb_polar=inputs["left_rgb_polar"],
            right_rgb_polar=inputs["right_rgb_polar"],
            left_ir=inputs["left_ir"],
            right_ir=inputs["right_ir"],
        )
        return output["disparity"]

    @torch.no_grad()
    def disparity_to_pointcloud(
        self,
        disparity: torch.Tensor,
        K: torch.Tensor,
        R_cam2world: torch.Tensor = None,
        t_cam2world: torch.Tensor = None,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
    ) -> torch.Tensor:
        """Convert disparity map to point cloud.

        Returns:
            (B, N, 3) point cloud
        """
        depth = disparity_to_depth(disparity, self.focal_length, self.baseline)
        mask = (depth > min_depth) & (depth < max_depth)
        return depth_to_pointcloud(depth, K, R=R_cam2world, t=t_cam2world, mask=mask)

    @torch.no_grad()
    def __call__(
        self,
        raw_left: torch.Tensor,
        raw_right: torch.Tensor,
        K: torch.Tensor,
        polar_left: torch.Tensor = None,
        polar_right: torch.Tensor = None,
        ir_left: torch.Tensor = None,
        ir_right: torch.Tensor = None,
        R_cam2world: torch.Tensor = None,
        t_cam2world: torch.Tensor = None,
        hdr_exposures_left: torch.Tensor = None,
        hdr_exposures_right: torch.Tensor = None,
        exposure_times: torch.Tensor = None,
    ) -> dict:
        """Full pipeline: raw -> ISP -> stereo -> depth -> point cloud.

        Returns:
            dict with "disparity", "depth", "pointcloud"
        """
        inputs = self.process_raw(
            raw_left, raw_right, polar_left, polar_right,
            ir_left, ir_right, hdr_exposures_left, hdr_exposures_right,
            exposure_times,
        )
        disparity = self.predict_disparity(inputs)
        depth = disparity_to_depth(disparity, self.focal_length, self.baseline)
        pointcloud = self.disparity_to_pointcloud(disparity, K, R_cam2world, t_cam2world)

        return {
            "disparity": disparity,
            "depth": depth,
            "pointcloud": pointcloud,
        }
