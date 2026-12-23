"""Appearance agreement between a frozen-time repair and real evidence."""
import cv2
import numpy as np


def _patch_sum(values):
    return cv2.boxFilter(values, cv2.CV_32F, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)


def agreement_margin(rgb, reference, hints):
    """Positive only when both the pixel and the surrounding hint patch agree."""
    error = cv2.absdiff(rgb, reference)
    error = error.max(axis=2).astype(np.float32)
    count = np.maximum(_patch_sum(hints.astype(np.float32)), 1)
    rms = np.sqrt(_patch_sum(error * error * hints) / count)
    # Allow more variation in sharp detail than in the patch as a whole.
    return 1 - np.maximum(error / 32, rms / 24)
