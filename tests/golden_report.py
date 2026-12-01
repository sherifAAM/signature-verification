"""Print how much preprocessing output differs from the golden fixtures on this machine.

    python -m tests.golden_report
"""

import platform
from pathlib import Path

import cv2

from tests.test_preprocess import FIXTURES, golden_diff

if __name__ == "__main__":
    print(f"platform: {platform.machine()} {platform.system()}, OpenCV {cv2.__version__}")
    for name in sorted(p.stem for p in Path(FIXTURES).glob("*.png")):
        m, f = golden_diff(name)
        print(f"  {name:15s} max diff {m:3d} gray levels, {f:.3%} of pixels differ")
