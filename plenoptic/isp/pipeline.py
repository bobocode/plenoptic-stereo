"""End-to-end ISP pipeline: black level, vignetting, demosaic, HDR, polarization."""

import torch
import torch.nn.functional as F

from .hdr import debevec_hdr_merge
from .polarization import compute_stokes, compute_aolp, compute_dolp


class ISPPipeline:
    """Image Signal Processing pipeline for plenoptic camera system."""

    def __init__(
        self,
        black_level: float = 0.0,
        vignetting_map: torch.Tensor = None,
        gamma: float = 2.2,
        polar_angles: list = None,
    ):
        self.black_level = black_level
        self.vignetting_map = vignetting_map
        self.gamma = gamma
        self.polar_angles = polar_angles or [0.0, 60.0, 120.0]

    def correct_black_level(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.black_level).clamp(min=0.0)

    def correct_vignetting(self, image: torch.Tensor) -> torch.Tensor:
        if self.vignetting_map is None:
            return image
        v = self.vignetting_map.to(image.device)
        return image / v.clamp(min=0.01)

    def demosaic_bilinear(self, bayer: torch.Tensor) -> torch.Tensor:
        """Simple bilinear demosaicing from RGGB Bayer pattern.

        Args:
            bayer: (B, 1, H, W) raw Bayer image
        Returns:
            (B, 3, H, W) RGB image
        """
        B, _, H, W = bayer.shape
        # RGGB pattern
        img = bayer.squeeze(1)
        rgb = torch.zeros(B, 3, H, W, device=bayer.device, dtype=bayer.dtype)

        # Extract channels from Bayer pattern
        rgb[:, 0, 0::2, 0::2] = img[:, 0::2, 0::2]  # R
        rgb[:, 1, 0::2, 1::2] = img[:, 0::2, 1::2]  # G1
        rgb[:, 1, 1::2, 0::2] = img[:, 1::2, 0::2]  # G2
        rgb[:, 2, 1::2, 1::2] = img[:, 1::2, 1::2]  # B

        # Bilinear interpolation to fill missing pixels
        kernel_size = 3
        for c in range(3):
            ch = rgb[:, c:c+1]
            mask = (ch > 0).float()
            ch_sum = F.avg_pool2d(F.pad(ch, [1,1,1,1], mode='reflect'), kernel_size, stride=1)
            mask_sum = F.avg_pool2d(F.pad(mask, [1,1,1,1], mode='reflect'), kernel_size, stride=1)
            interpolated = ch_sum / mask_sum.clamp(min=1e-6)
            rgb[:, c:c+1] = torch.where(mask > 0, ch, interpolated)

        return rgb

    def process_hdr(
        self,
        exposures: torch.Tensor,
        exposure_times: torch.Tensor,
    ) -> torch.Tensor:
        """Process multiple exposures into HDR.

        Args:
            exposures: (B, N, C, H, W)
            exposure_times: (N,)
        Returns:
            (B, C, H, W) HDR image
        """
        return debevec_hdr_merge(exposures, exposure_times, gamma=self.gamma)

    def process_polarization(self, polar_images: torch.Tensor) -> dict:
        """Process polarized images to get AOLP and DOLP.

        Args:
            polar_images: (B, N, H, W) — N polarized grayscale images
        Returns:
            dict with "stokes" (B,3,H,W), "aolp" (B,1,H,W), "dolp" (B,1,H,W)
        """
        stokes = compute_stokes(polar_images, angles_deg=self.polar_angles)
        aolp = compute_aolp(stokes)
        dolp = compute_dolp(stokes)
        return {"stokes": stokes, "aolp": aolp, "dolp": dolp}

    def __call__(
        self,
        raw: torch.Tensor,
        is_bayer: bool = False,
        polar_images: torch.Tensor = None,
        hdr_exposures: torch.Tensor = None,
        exposure_times: torch.Tensor = None,
    ) -> dict:
        """Run the full ISP pipeline.

        Args:
            raw: (B, C, H, W) raw or pre-demosaiced image
            is_bayer: if True, raw is (B, 1, H, W) Bayer pattern
            polar_images: optional polarized images
            hdr_exposures: optional multi-exposure stack
            exposure_times: required if hdr_exposures provided
        Returns:
            dict with "rgb", and optionally "aolp", "dolp", "hdr"
        """
        result = {}

        # Black level + vignetting
        img = self.correct_black_level(raw)
        img = self.correct_vignetting(img)

        # Demosaic
        if is_bayer:
            img = self.demosaic_bilinear(img)

        result["rgb"] = img

        # HDR
        if hdr_exposures is not None and exposure_times is not None:
            hdr = self.process_hdr(hdr_exposures, exposure_times)
            result["hdr"] = hdr

        # Polarization
        if polar_images is not None:
            polar = self.process_polarization(polar_images)
            result.update(polar)

        return result
