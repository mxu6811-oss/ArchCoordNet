from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_new2.tooth_landmark_net import ToothLandmark
from reproducibility import set_seed


def main() -> None:
    set_seed(1)
    model = ToothLandmark().cpu().eval()
    points = torch.randn(1, 16, 512, 3)
    mask = torch.ones(1, 16, dtype=torch.bool)
    with torch.inference_mode():
        fixed, cusp, heatmap = model(points, mask)
    assert fixed.shape == (16, 20), fixed.shape
    assert cusp.shape == (16, 35), cusp.shape
    assert heatmap.shape == (16, 512), heatmap.shape
    assert torch.all((heatmap >= 0) & (heatmap <= 1)), (heatmap.min(), heatmap.max())
    print("CPU forward pass: OK")
    print("fixed:", tuple(fixed.shape))
    print("cusp:", tuple(cusp.shape))
    print("heatmap:", tuple(heatmap.shape))


if __name__ == "__main__":
    main()
