"""Hosted demonstration boundaries and independent visitor sessions."""
import hashlib
import io
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest
import hosted_runtime as runtime


def test_image_limits_and_resize():
    raw=io.BytesIO();Image.new('RGB',(1800,900),(1,2,3)).save(raw,format='PNG')
    image=runtime.prepare_image(raw.getvalue())
    assert image.shape==(512,1024,3) and image[0,0].tolist()==[3,2,1]
    with pytest.raises(ValueError,match='10 MB'):runtime.prepare_image(b'0'*(runtime.IMAGE_LIMIT+1))


def test_asset_checksum_failure_never_installs(tmp_path,monkeypatch):
    class Response(io.BytesIO):
        def __enter__(self):return self
        def __exit__(self,*args):self.close()
    monkeypatch.setattr(runtime.urllib.request,'urlopen',lambda *a,**kw:Response(b'wrong asset'))
    destination=tmp_path/'model.pt'
    with pytest.raises(ValueError,match='checksum'):runtime.checked_download('https://example.test/model',destination,'0'*64)
    assert not destination.exists() and not destination.with_suffix('.download').exists()


def test_busy_inference_rejected_and_lock_released():
    with runtime.compute_slot():
        with pytest.raises(ValueError,match='Another demonstration'):
            with runtime.compute_slot():pass
    with runtime.compute_slot():pass


def app():return AppTest.from_file(str(Path(__file__).resolve().parents[1]/'hosted_app.py')).run(timeout=90)


def test_hosted_navigation_has_no_training_editing_or_camera_controls():
    demo=app()
    options=demo.sidebar.radio[0].options
    for label in options:
        demo.sidebar.radio[0].set_value(label).run(timeout=90)
        assert not demo.exception and not demo.error
        buttons=[b.label for b in demo.button]
        assert not any('start training' in b.lower() or 'pilot' in b.lower() or 'webcam' in b.lower() or 'Import photos'==b for b in buttons)


def test_results_do_not_cross_sessions_or_input_changes():
    first=app();first.sidebar.radio[0].set_value(first.sidebar.radio[0].options[2]).run(timeout=90)
    next(b for b in first.button if b.label=='Compare edge detectors').click().run(timeout=90)
    assert not first.error and not first.exception
    assert '02' in first.session_state['demo_downloads'] and 'result_02' in first.session_state
    second=app();second.sidebar.radio[0].set_value('Session downloads').run(timeout=90)
    assert not second.get('download_button')
    next(s for s in first.selectbox if s.label=='Sample image').set_value('Coffee').run(timeout=90)
    assert 'result_02' not in first.session_state


def test_pages_have_all_labs_and_configured_public_app_link(tmp_path):
    from ci.build_pages import build
    root=build(tmp_path);text=(root/'index.html').read_text(encoding='utf-8')
    assert all(f'id="lab{i}"' in text for i in range(1,8))
    assert (root/'PCA_analysis.pdf').is_file()
    assert len(list((root/'figures').glob('*.png')))==8
    assert 'localhost' not in text and '127.0.0.1' not in text
    configured=runtime.assets().get('app_url')
    if configured:assert f'href="{configured}"' in text
    else:assert 'Open the laboratory app' not in text
