import numpy as np
import pytest

from courtvision.court import NBA


def look_at_camera(center, target, f=1400.0, size=(1920, 1080)):
    """Synthetic broadcast camera: returns (P, K, R, t, size)."""
    center, target = np.asarray(center, float), np.asarray(target, float)
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ center
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    return K @ np.column_stack([R, t]), K, R, t, size


@pytest.fixture
def broadcast_cam():
    # Mid-court, high in the stands on the near sideline, looking at the court centre.
    return look_at_camera(center=(NBA.length / 2, -14.0, 9.0), target=(NBA.length / 2, NBA.width / 2, 0.0))


def floor_homography(P):
    """Image -> court homography implied by a 3x4 camera."""
    G = P[:, [0, 1, 3]]
    H = np.linalg.inv(G)
    return H / H[2, 2]


@pytest.fixture(autouse=True)
def _offline_nba(monkeypatch):
    """Tests never reach NBA.com or GitHub: the GitHub copies (mirror.py) are off unless a test
    serves them, the hosts' answered / down bookkeeping starts empty, and retries don't wait."""
    from courtvision import mirror, pbp

    def off(url, cache_dir=None, timeout=None):
        raise ConnectionError("no network in tests")
    monkeypatch.setattr(mirror, "_download", off)
    monkeypatch.setattr(mirror, "_MEMO", {})
    monkeypatch.setattr(pbp, "_DOWN", set())
    monkeypatch.setattr(pbp, "_FAILS", {})
    monkeypatch.setattr(pbp, "_ANSWERED", set())
    monkeypatch.setattr(pbp, "RETRY_WAIT", 0.0)
