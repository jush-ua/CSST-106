"""Bounded, session-private processing for the public demonstration app."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from core import ROOT, DATA

IMAGE_LIMIT = 10 * 1024 * 1024
VIDEO_LIMIT = 25 * 1024 * 1024
MAX_SIDE = 1024
MAX_FRAMES = 300
_compute_lock = threading.Lock()


def assets():
    return json.loads((ROOT/'deployment/assets.json').read_text(encoding='utf-8'))


def checked_download(url, destination, sha256):
    if not sha256 or len(sha256)!=64:
        raise ValueError('The runtime asset checksum has not been configured.')
    destination=Path(destination)
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest()==sha256:return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.download')
    try:
        with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as out:
            while chunk:=response.read(1024*1024):out.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest()!=sha256:
            raise ValueError('Runtime download checksum mismatch. Try again after the deployment is repaired.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def prepare_image(raw):
    if len(raw)>IMAGE_LIMIT:raise ValueError('Choose an image no larger than 10 MB.')
    with Image.open(io.BytesIO(raw)) as source:
        if source.width*source.height>40_000_000:raise ValueError('Choose an image with at most 40 million pixels.')
        image=np.asarray(source.convert('RGB'))[:,:,::-1].copy()
    h,w=image.shape[:2]
    if max(h,w)>MAX_SIDE:image=cv2.resize(image,(round(w*MAX_SIDE/max(h,w)),round(h*MAX_SIDE/max(h,w))))
    return image


@contextlib.contextmanager
def compute_slot():
    if not _compute_lock.acquire(blocking=False):raise ValueError('Another demonstration is processing. Please try again shortly.')
    try:yield
    finally:_compute_lock.release()


def ensure_surf():
    from feature_runner import surf_python
    if surf_python().exists():return surf_python()
    if sys.platform!='linux':raise ValueError('Install the local SURF environment with setup-surf.ps1.')
    runtime=DATA/'runtime/surf'
    python=runtime/'bin/python'
    if not (runtime/'.ready').exists():
        package=checked_download(assets()['surf']['url'],DATA/'cache/surf.tar.gz',assets()['surf']['sha256'])
        subprocess.run([sys.executable,'-m','venv',str(runtime)],check=True,timeout=60,capture_output=True)
        subprocess.run([str(python),'-m','pip','install','numpy==1.26.4'],check=True,timeout=180,capture_output=True)
        # Only flat, regular files from the pinned build artifact are accepted.
        import sysconfig
        site=subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
        with tarfile.open(package) as archive:
            for member in archive.getmembers():
                if member.isdir():continue
                name=Path(member.name).name
                if not member.isfile() or member.name.lstrip('./')!=name or not (name.endswith('.so') or name.endswith('.txt')):
                    raise ValueError('Invalid SURF runtime archive entry.')
                (Path(site)/name).write_bytes(archive.extractfile(member).read())
    try:
        subprocess.run([str(python),'-c','import cv2;cv2.xfeatures2d.SURF_create(400)'],check=True,timeout=30,capture_output=True)
    except subprocess.SubprocessError as exc:
        raise ValueError('The Linux SURF runtime could not be initialized.') from exc
    (runtime/'.ready').touch()
    os.environ['CSST106_SURF_PYTHON']=str(python)
    return python


def run_features(image, second, threshold, upright, ratio):
    from feature_runner import run_surf_comparison
    with compute_slot(),tempfile.TemporaryDirectory(prefix='csst106-surf-') as temporary:
        ensure_surf();folder=Path(temporary)
        cv2.imwrite(str(folder/'a.png'),image);cv2.imwrite(str(folder/'b.png'),second)
        return run_surf_comparison(folder,threshold,upright,ratio)


def run_model(image=None, model='pretrained', video=None, semantic=False):
    """Fresh worker processes free model memory after every request."""
    with compute_slot(),tempfile.TemporaryDirectory(prefix='csst106-inference-') as temporary:
        folder=Path(temporary)
        params={'model':model,'semantic':semantic,'max_frames':MAX_FRAMES,'max_side':MAX_SIDE}
        if model=='custom' and not semantic:
            record=assets()['custom_model']
            params['weights']=str(checked_download(record['url'],DATA/'models/lab06-best.pt',record['sha256']))
        if video is not None:
            if len(video)>VIDEO_LIMIT:raise ValueError('Choose a video no larger than 25 MB.')
            (folder/'input.mp4').write_bytes(video);params['video']=True
        else:cv2.imwrite(str(folder/'input.png'),image)
        (folder/'request.json').write_text(json.dumps(params))
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg')
        process=subprocess.run([sys.executable,str(ROOT/'demo_worker.py'),str(folder)],env=env,
                               capture_output=True,text=True,timeout=600 if video is not None else 240)
        if process.returncode:
            error=json.loads((folder/'error.json').read_text())['message'] if (folder/'error.json').exists() else 'Model processing failed. Please retry.'
            raise ValueError(error)
        result=json.loads((folder/'result.json').read_text())
        outputs={p.name:p.read_bytes() for p in folder.iterdir() if p.name.startswith('output')}
        return outputs,result
