import io
import sys
from importlib.metadata import version
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import scipy.signal
import viser
assert sys.prefix != sys.base_prefix
assert cv2.__version__ == "4.11.0"
ok, encoded = cv2.imencode(".png", np.zeros((32, 32, 3), dtype=np.uint8))
assert ok and len(encoded) > 0
assert len(mp.solutions.pose.PoseLandmark) == 33
with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
    assert pose.process(np.zeros((128, 128, 3), dtype=np.uint8)).pose_landmarks is None
assert np.allclose(scipy.signal.savgol_filter(np.arange(7), 5, 2), np.arange(7))
plt.plot([0, 1])
buf = io.BytesIO()
plt.savefig(buf, format="png")
assert buf.getvalue().startswith(b"\x89PNG")
plt.close()
assert callable(viser.ViserServer)
for package in ("mediapipe", "opencv-contrib-python", "opencv-python", "numpy", "scipy", "matplotlib", "viser", "jax", "jaxlib"):
    print(f"{package}=={version(package)}")
print("PASS: isolated environment, OpenCV PNG, MediaPipe 33-index enum and blank frame, SciPy, Matplotlib and Viser import.")
