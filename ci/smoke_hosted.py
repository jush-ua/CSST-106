"""Exercise actual Linux SURF, pretrained/custom YOLO, video and DeepLab."""
import json
import tempfile
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from core import sample
from hosted_runtime import run_features,run_model

image=sample('Camera')
images,rows=run_features(image,cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE),400,False,.75)
assert 'SURF_matches' in images and any(r.get('opencv_version')=='4.12.0' for r in rows)
for model in ('pretrained','custom'):
    outputs,metrics=run_model(sample('Coffee'),model)
    assert outputs['output_detections.png'] and 'detections' in metrics
with tempfile.TemporaryDirectory() as temporary:
    path=Path(temporary)/'input.mp4';image=sample('Coffee')
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),12,(image.shape[1],image.shape[0]))
    for _ in range(3):writer.write(image)
    writer.release()
    outputs,metrics=run_model(video=path.read_bytes())
    assert metrics['frames']==metrics['decoded_output_frames']==3
outputs,metrics=run_model(sample('Camera'),semantic=True)
assert outputs['output_labels.png'] and metrics['legend']
print('Actual hosted inference smoke test passed')
