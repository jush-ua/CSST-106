"""CPU inference worker for hosted image/video demonstrations; never trains."""
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from core import DATA


def process(folder):
    import torch
    torch.set_num_threads(2)
    params=json.loads((folder/'request.json').read_text());start=time.perf_counter()
    if params['semantic']:
        from PIL import Image
        from torchvision.models.segmentation import deeplabv3_resnet50,DeepLabV3_ResNet50_Weights
        weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
        model=deeplabv3_resnet50(weights=weights).eval()
        image=Image.open(folder/'input.png').convert('RGB')
        with torch.inference_mode():
            logits=model(weights.transforms()(image).unsqueeze(0))['out']
            logits=torch.nn.functional.interpolate(logits,size=(image.height,image.width),mode='bilinear',align_corners=False)
            pred=logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        palette=np.random.default_rng(42).integers(40,245,(21,3),dtype=np.uint8);palette[0]=0
        rgb=palette[pred];overlay=(np.asarray(image)*.55+rgb*.45).astype(np.uint8)
        Image.fromarray(pred).save(folder/'output_labels.png');Image.fromarray(overlay).save(folder/'output_overlay.png')
        return {'legend':{str(int(c)):weights.meta['categories'][c] for c in np.unique(pred)},'seconds':time.perf_counter()-start}
    from ultralytics import YOLO
    path=params.get('weights',str(DATA/'models/yolo11n.pt'))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    model=YOLO(path)
    def predict(frame):
        h,w=frame.shape[:2];limit=params['max_side']
        if max(h,w)>limit:frame=cv2.resize(frame,(round(w*limit/max(h,w)),round(h*limit/max(h,w))))
        prediction=model.predict(frame,conf=.25,device='cpu',verbose=False)[0]
        boxes=[{'class':prediction.names[int(b.cls[0])],'confidence':float(b.conf[0]),'xyxy':b.xyxy[0].tolist()} for b in prediction.boxes]
        return prediction.plot(),boxes
    if not params.get('video'):
        output,boxes=predict(cv2.imread(str(folder/'input.png')))
        cv2.imwrite(str(folder/'output_detections.png'),output)
        return {'detections':boxes,'seconds':time.perf_counter()-start,'confidence':.25}
    cap=cv2.VideoCapture(str(folder/'input.mp4'));writer=None;count=0;detections=0
    if cap.get(cv2.CAP_PROP_FRAME_COUNT)>params['max_frames']:
        cap.release();raise ValueError('Video exceeds 300 frames. Choose a shorter clip.')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or not 0<fps<=120:fps=30.
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if count>=params['max_frames']:raise ValueError('Video exceeds 300 frames. Choose a shorter clip.')
            output,boxes=predict(frame)
            if writer is None:writer=cv2.VideoWriter(str(folder/'output_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(output.shape[1],output.shape[0]))
            if not writer.isOpened():raise ValueError('Video encoder unavailable.')
            writer.write(output);count+=1;detections+=len(boxes)
    finally:
        cap.release()
        if writer:writer.release()
    if not count:raise ValueError('No video frames could be decoded.')
    check=cv2.VideoCapture(str(folder/'output_video.mp4'));decoded=0
    while check.read()[0]:decoded+=1
    check.release()
    if decoded!=count:raise ValueError('Output video verification failed.')
    return {'frames':count,'decoded_output_frames':decoded,'source_fps':fps,'detections':detections,'seconds':time.perf_counter()-start}


if __name__=='__main__':
    folder=Path(sys.argv[1])
    try:(folder/'result.json').write_text(json.dumps(process(folder),indent=2))
    except Exception as exc:
        (folder/'error.json').write_text(json.dumps({'message':str(exc)}));raise
