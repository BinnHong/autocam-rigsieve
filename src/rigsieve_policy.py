"""Ground-truth-free camera selection from nominal-rig reference statistics."""

import numpy as np


TOKEN_QUANTILE = 0.90
GAIN_QUANTILE = 0.95


def clean_thresholds(clean_cases, target_scene):
    """Calibrate per-camera limits on nominal cases from other scenes only."""
    reference = [case for scene, case in clean_cases if scene != target_scene]
    if not reference:
        raise ValueError("Camera selection requires nominal frames from other scenes")
    shares = np.asarray([case["token_shares"] for case in reference])
    scores = np.asarray([case["scores"] for case in reference])
    gains = scores[:, 1:] - scores[:, :1]
    return {
        "reference_frames": len(reference),
        "token_share": np.quantile(shares, TOKEN_QUANTILE, axis=0, method="higher"),
        "score_gain": np.maximum(0, np.quantile(gains, GAIN_QUANTILE, axis=0, method="higher")),
    }


def choose_camera(token_shares, scores, thresholds, *, use_token_gate=True):
    """Return 0 to keep the rig, or the one-based index of the camera to remove."""
    gains = np.asarray(scores[1:]) - scores[0]
    passed = gains > thresholds["score_gain"]
    if use_token_gate:
        passed &= np.asarray(token_shares) > thresholds["token_share"]
    if not passed.any():
        return 0
    return int(np.where(passed, gains, -np.inf).argmax()) + 1
