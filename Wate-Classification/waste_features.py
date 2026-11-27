"""Hand-crafted features (1375 per image): HSV 512 + RGB 24 + RGB stats 6 + HOG 576 + LBP 256 + edge 1."""
import cv2
import numpy as np

IMG_SIZE = (128, 128)
FEATURE_COUNT = 1375


def hsv_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    h = h.flatten().astype(np.float32)
    return h / (h.sum() + 1e-7)


def rgb_hist(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = []
    for c in range(3):
        h = cv2.calcHist([rgb], [c], None, [8], [0, 256]).flatten()
        out.extend(h / (h.sum() + 1e-7))
    return np.array(out, dtype=np.float32)


def rgb_stats(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = []
    for c in range(3):
        out += [rgb[:, :, c].mean(), rgb[:, :, c].std()]
    return np.array(out, dtype=np.float32)


def hog_features(img, cell=16, bins=9):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    feats = []
    for y in range(0, gray.shape[0], cell):
        for x in range(0, gray.shape[1], cell):
            hist, _ = np.histogram(ang[y:y + cell, x:x + cell], bins=bins,
                                   range=(0, 180), weights=mag[y:y + cell, x:x + cell])
            hist = hist.astype(np.float32)
            feats.extend(hist / (np.linalg.norm(hist) + 1e-7))
    return np.array(feats, dtype=np.float32)


def lbp_hist(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    center = gray[1:-1, 1:-1]
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    lbp = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(shifts):
        nb = gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx]
        lbp |= (nb >= center).astype(np.uint8) << bit
    hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-7)


def edge_density(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.array([np.mean(cv2.Canny(gray, 100, 200) > 0)], dtype=np.float32)


def extract_features(image_bgr):
    if image_bgr is None:
        raise ValueError("Invalid input image.")
    img = cv2.resize(image_bgr, IMG_SIZE)
    vec = np.concatenate([hsv_hist(img), rgb_hist(img), rgb_stats(img),
                          hog_features(img), lbp_hist(img), edge_density(img)])
    return vec.astype(np.float32)
