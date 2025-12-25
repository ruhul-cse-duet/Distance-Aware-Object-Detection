import torch
from huggingface_hub import hf_hub_download
from depth_anything_v2.dpt import DepthAnythingV2

class DepthEstimator:
    def __init__(self, device):
        self.device = device

        # 🔥 MUST MATCH vits checkpoint
        self.model = DepthAnythingV2(
            encoder="vits",
            features=64,
            out_channels=[48, 96, 192, 384]
        ).to(device)

        ckpt = hf_hub_download(
            repo_id="depth-anything/Depth-Anything-V2-Small",
            filename="depth_anything_v2_vits.pth"
        )

        self.model.load_state_dict(
            torch.load(ckpt, map_location=device),
            strict=True
        )
        self.model.eval()

    def infer(self, frame):
        with torch.no_grad():
            return self.model.infer_image(frame)
