"""Regenerate golden preprocessing fixtures (tests/fixtures/*.png + *.npy).

    python -m tests.make_golden

Only run this when a preprocessing change is intended. The same fixtures are
reused in Phase 4 for the Python-vs-app parity check.
"""

from pathlib import Path

import cv2
import numpy as np

from data.augment import augment
from data.preprocess import preprocess, read_image
from tests.synthetic import draw_signature, person_base

FIXTURES = Path(__file__).parent / "fixtures"


def main():
    FIXTURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(123)
    images = {
        "clean_scan": draw_signature(person_base(rng), rng, 0.01),
        "wide_signature": draw_signature(person_base(rng, 60), rng, 0.01, size=(200, 900)),
        "tall_signature": draw_signature(person_base(rng), rng, 0.01, size=(500, 400)),
    }
    images["photo_like"] = augment(images["clean_scan"], np.random.default_rng(7))
    for name, img in images.items():
        path = FIXTURES / f"{name}.png"
        cv2.imwrite(str(path), img)
        out = preprocess(read_image(str(path))).image  # read back, exactly as the test does
        np.save(FIXTURES / f"{name}.npy", np.round(out * 255).astype(np.uint8))
        print("wrote", path)


if __name__ == "__main__":
    main()
