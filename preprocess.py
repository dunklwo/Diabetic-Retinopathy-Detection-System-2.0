"""
Graham preprocessing pipeline for retinal fundus images.
"""
import cv2
import numpy as np
import torch

HEIGHT, WIDTH = 384, 384


def crop_black_borders(img, tol=7):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]


def circle_crop(img):
    img = crop_black_borders(img)
    h, w = img.shape[:2]
    side = max(h, w)
    padded = np.zeros((side, side, 3), dtype=img.dtype)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    padded[y_off:y_off+h, x_off:x_off+w] = img
    cx, cy, r = side // 2, side // 2, side // 2
    mask = np.zeros((side, side), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    result = cv2.bitwise_and(padded, padded, mask=mask)
    return crop_black_borders(result)


def graham_normalization(img, sigma=10):
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    out = cv2.addWeighted(img, 4, blurred, -4, 128)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_pil(pil_image):
    """Returns (original_resized uint8, graham_processed uint8) both 384×384."""
    img = np.array(pil_image.convert("RGB"))
    cropped = circle_crop(img)
    resized = cv2.resize(cropped, (WIDTH, HEIGHT))
    graham  = graham_normalization(resized)
    return resized, graham


def preprocess_for_model(pil_image):
    """Full pipeline → float tensor (1,3,384,384) in [-1,1]."""
    _, graham = preprocess_pil(pil_image)
    t = torch.from_numpy(graham).float() / 255.0
    t = t.permute(2, 0, 1)
    t = (t - 0.5) / 0.5
    return t.unsqueeze(0)
