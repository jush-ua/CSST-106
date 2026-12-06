"""Build the GitHub Pages entry page from published laboratory evidence."""
import html
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build(destination=None):
    out=Path(destination) if destination else ROOT/'site'
    out.mkdir(parents=True,exist_ok=True)
    assets=json.loads((ROOT/'deployment/assets.json').read_text())
    labs=[('Image manipulation','Pixels, channels and geometry','lab01/comparison.png'),
          ('Sobel and Canny','Gradient strength and thin boundaries','lab02/comparison.png'),
          ('Histogram and contrast','Global and local intensity mappings','lab03/low_contrast/comparison.png'),
          ('Features and matching','SURF, upright SURF, SIFT and ORB','lab04/rotation/SURF_matches.png'),
          ('PCA eigenfaces','A compact representation for face recognition','pca/eigenfaces.png'),
          ('YOLO11 detection','Custom bottle, cup and phone detection','lab06_custom/results.png'),
          ('Segmentation','From intensity regions to semantic classes','lab07/natural_scene/comparison.png')]
    cards=[]
    for index,(title,description,picture) in enumerate(labs,1):
        source=ROOT/'examples'/picture;target=out/'figures'/f'lab{index:02}.png';target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,target)
        folder='pca' if index==5 else 'lab06_custom' if index==6 else f'lab{index:02}'
        file='PCA_analysis.pdf' if index==5 else 'ANALYSIS.md'
        cards.append(f'''<article id="lab{index}"><div class="number">{index:02}</div><div><h2>{title}</h2><p>{description}</p><img src="figures/lab{index:02}.png" alt="Saved Lab {index} experiment output" loading="lazy"><a href="https://github.com/jush-ua/CSST-106/blob/main/examples/{folder}/{file}">Read the experiment analysis ↗</a></div></article>''')
    if assets.get('app_url'):
        app=f'<a class="button" href="{html.escape(assets["app_url"],quote=True)}">Open the laboratory app ↗</a><p class="note">The free host may need a moment to wake up. Image processing and inference run on CPU.</p>'
    else:
        app='<p class="notice">The interactive app is being prepared for hosting. The completed experiments and source are available below.</p>'
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f6f1;color:#172c2a;font:17px/1.65 Georgia,"Times New Roman",serif}a{color:#116d60;text-underline-offset:4px}a:focus-visible{outline:3px solid #116d60;outline-offset:5px}header,main,footer{max-width:1120px;margin:auto;padding:28px}header{display:flex;justify-content:space-between;border-bottom:1px solid #ccd8d0;font:15px/1.5 system-ui,sans-serif}nav a{margin-left:20px}.hero{display:grid;grid-template-columns:1.4fr 1fr;gap:44px;padding:55px 0 65px;align-items:center}.hero h1{font-weight:400;font-size:clamp(42px,6vw,70px);line-height:1.06;letter-spacing:-.045em;margin:0 0 24px}.hero p{max-width:60ch}.hero img{width:100%;border:1px solid #ccd8d0;background:white}.button{display:inline-block;background:#116d60;color:white;padding:13px 23px;text-decoration:none;font:600 16px/1.5 system-ui,sans-serif;margin:12px 0}.note{font:14px/1.5 system-ui,sans-serif;color:#4c625b}.notice{padding:15px;border-left:3px solid #116d60;background:#e7eee7}article{display:grid;grid-template-columns:85px 1fr;gap:20px;border-top:1px solid #ccd8d0;padding:35px 0 45px;scroll-margin-top:20px}.number{font:30px/1.3 system-ui,sans-serif;color:#116d60}h2{font-size:32px;font-weight:400;line-height:1.2;margin:0}article p{margin:9px 0 24px;color:#4c625b}article img{display:block;max-height:430px;max-width:100%;width:auto;margin:0 0 18px;background:white}footer{border-top:1px solid #ccd8d0;font:14px/1.65 system-ui,sans-serif;padding-bottom:50px}.links{display:flex;flex-wrap:wrap;gap:20px;font:15px system-ui,sans-serif}@media(max-width:700px){header,main,footer{padding:20px}header{display:block}nav{margin-top:12px}nav a:first-child{margin-left:0}.hero{display:block;padding:35px 0}.hero img{margin-top:25px}article{grid-template-columns:40px 1fr;gap:12px}h2{font-size:27px}.number{font-size:22px}}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}'''
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Seven CSST106 computer vision laboratory experiments, interactive demonstrations and measured results."><title>CSST106 · Vision laboratory</title><style>{css}</style></head><body><header><span>CSST106 · BSCS4B · 2026–2027</span><nav aria-label="Project links"><a href="#experiments">Experiments</a><a href="https://github.com/jush-ua/CSST-106">Source code ↗</a></nav></header><main><section class="hero"><div><h1>Seeing images<br>as data.</h1><p>Seven experiments in computer vision: manipulate pixels, compare features, recognize faces and interpret a scene.</p>{app}<div class="links"><a href="PCA_analysis.pdf">PCA digital report</a><a href="https://github.com/jush-ua/CSST-106#start">Run locally</a></div></div><img src="figures/lab1-hero.png" alt="Image manipulation comparison: original, grayscale and transformed images"></section><section id="experiments" aria-label="Seven laboratory experiments">{''.join(cards)}</section></main><footer><p>A student laboratory project built with Python, OpenCV, scikit-learn, PyTorch and Streamlit. Online demonstrations include image processing and inference; training and dataset editing run locally.</p><p>Public image sources and imported annotation provenance are documented in the repository. COCO-based detection results are a classroom fine-tuning experiment, not an independent benchmark. Live webcam testing is not included.</p></footer></body></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    shutil.copyfile(ROOT/'examples/lab01/comparison.png',out/'figures/lab1-hero.png')
    shutil.copyfile(ROOT/'examples/pca/PCA_analysis.pdf',out/'PCA_analysis.pdf')
    (out/'.nojekyll').touch()
    checksums={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(out.rglob('*')) if p.is_file() and p.name!='site-manifest.json'}
    (out/'site-manifest.json').write_text(json.dumps(checksums,indent=2)+'\n',encoding='utf-8')
    print(out)
    return out


if __name__=='__main__':build()
