"""Image enhancement for low light (risk plan of the project: contrast enhancement with CLAHE).

CLAHE (contrast limited adaptive histogram equalization) raises the local contrast, which brings back part of the eye
detail in dark images. It is applied to the lightness channel only, so the colours stay the same. Measured with
tools/low_light_test.py on 15 labeled videos: in artificially darkened videos it raised the blink recall from 77.9 % to
81.7 % (brightness x0.25) and from 57.7 % to 66.3 % (x0.12), and it did not hurt in normal light (86.5 % -> 87.5 %);
it costs about 4-5 ms per frame.
"""
import cv2


def make_clahe(clip_limit=2.0, tile_grid=(8, 8)):
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)


def apply_clahe(frame, clahe):
    """Returns a new BGR frame with CLAHE applied to the lightness channel."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
