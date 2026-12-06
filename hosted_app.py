"""Public, session-private demonstration interface for seven laboratory experiments."""
import io
import json
import zipfile
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from core import ROOT, DATA, sample, png, manipulate, edges, contrast, segmentation
from hosted_runtime import prepare_image, run_features, run_model

LABS=['Overview','01 · Image manipulation','02 · Sobel and Canny','03 · Histogram and contrast',
      '04 · Features and matching','05 · PCA eigenfaces','06 · YOLO11 detection','07 · Segmentation','Session downloads']


def reference(lab):
    folder=ROOT/'examples'/lab
    analysis=folder/'ANALYSIS.md'
    if analysis.exists():st.markdown(analysis.read_text(encoding='utf-8'))
    for name in ('DEMO_ANALYSIS.md',):
        if (folder/name).exists():
            with st.expander('Reserved-image error analysis'):st.markdown((folder/name).read_text(encoding='utf-8'))
    figures=sorted(p for p in folder.rglob('*.png') if p.stem in ('comparison','histograms','seed_sensitivity','marker_sensitivity','results','confusion_matrix','overlay'))
    if figures:
        chosen=st.selectbox('Saved figure',figures,format_func=lambda p:str(p.relative_to(folder)),key=lab+'_figure')
        st.image(str(chosen),width='stretch');st.download_button('Download saved figure',chosen.read_bytes(),chosen.name)


def input_image(lab,default='Camera'):
    options=['Camera','Astronaut','Coffee','Coins']
    if lab=='02':options.insert(0,'Packaged input.jpg');default='Packaged input.jpg'
    choice=st.selectbox('Sample image',options,index=options.index(default),key=lab+'_sample')
    upload=st.file_uploader('Or upload an image (up to 10 MB)',type=['jpg','jpeg','png'],key=lab+'_upload',max_upload_size=10)
    if upload:return prepare_image(upload.getvalue())
    if choice=='Packaged input.jpg':return prepare_image((ROOT/'examples/lab02/input.jpg').read_bytes())
    return sample(choice)


def results(lab,images,metrics=None):
    entries={name+'.png':png(a) for name,a in images.items()}
    for i,(name,a) in enumerate(images.items()):
        if i%3==0:cols=st.columns(3)
        with cols[i%3]:st.image(a,channels='BGR' if a.ndim==3 else 'RGB',caption=name.replace('_',' ').capitalize(),width='stretch')
    if metrics:st.json(metrics,expanded=False)
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in entries.items():z.writestr(name,raw)
        z.writestr('metrics.json',json.dumps(metrics or {},indent=2))
    raw=archive.getvalue()
    st.download_button('Download this comparison',raw,f'lab{lab}-results.zip','application/zip')
    # Only the current session's most recent three results are retained in memory.
    records=st.session_state.setdefault('demo_downloads',{})
    records.pop(lab,None)
    records[lab]=raw
    while len(records)>3:records.pop(next(iter(records)))


def main():
    st.set_page_config(page_title='CSST106 · Vision laboratory',layout='wide')
    DATA.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    st.markdown('''<style>.block-container{max-width:1320px;padding-top:4.5rem}h1{letter-spacing:-.025em}
    [data-testid="stSidebar"]{border-right:1px solid #dce5e1}a{text-underline-offset:3px}</style>''',unsafe_allow_html=True)
    with st.sidebar:
        st.title('Vision laboratory');st.caption('CSST106 · BSCS4B · 2026–2027')
        page=st.radio('Laboratory navigation',LABS,label_visibility='collapsed')
        st.divider();st.caption('Online demonstrations · CPU processing')
        st.link_button('Source and setup','https://github.com/jush-ua/CSST-106')
    st.caption('Uploads are processed temporarily. Download outputs before leaving the session. Images: 10 MB / 1,024 px; videos: 25 MB / 300 frames.')
    try:
        if page=='Overview':
            st.title('Seven experiments in computer vision')
            st.write('Explore image operations, feature extraction, face recognition, detection and segmentation. Run an image demonstration or inspect the completed experiments and analyses.')
            st.image(str(ROOT/'examples/lab01/comparison.png'),caption='Image representation and transformations',width='stretch')
            st.dataframe(pd.DataFrame([(x.split(' · ')[0],x.split(' · ')[1]) for x in LABS[1:8]],columns=['Lab','Experiment']),hide_index=True,width='stretch')
            st.info('Long training runs and dataset editing are available in the local app. The online demo includes their completed results. Live webcam testing is outside this deployment.')
            return
        if page=='Session downloads':
            st.title('Session downloads')
            records=st.session_state.get('demo_downloads',{})
            if not records:st.info('Run a comparison to create a downloadable result.')
            for lab,raw in records.items():st.download_button('Download Lab '+lab,raw,f'lab{lab}-results.zip','application/zip',key='saved_'+lab)
            if st.button('Clear session results'):st.session_state.pop('demo_downloads',None);st.rerun()
            return
        lab=page[:2];st.title(page[5:])
        if lab=='05':
            folder=ROOT/'examples/pca';report=json.loads((folder/'result.json').read_text())
            st.write('Completed LFW experiment: training-only 150-component whitened PCA and balanced RBF SVM.')
            st.metric('Held-out accuracy',f"{report['report']['accuracy']:.1%}")
            st.json(report,expanded=False)
            for name in ('variance.png','eigenfaces.png','first_last.png','predictions.png','failures.png'):st.image(str(folder/name),caption=name.replace('_',' ').replace('.png',''),width='stretch')
            st.download_button('Download PCA digital PDF',(folder/'PCA_analysis.pdf').read_bytes(),'PCA_analysis.pdf','application/pdf')
            return
        if lab=='06':
            inference,completed=st.tabs(['Image and video inference','Dataset and completed training'])
            with completed:
                st.write('257 curated COCO images; bottle, cup and phone; grouped train/validation/test split 180/39/38. Source annotations were imported, visually reviewed and corrected.')
                st.json(json.loads((ROOT/'examples/lab06_custom/result.json').read_text()),expanded=False)
                reference('lab06_custom')
                st.link_button('Image sources and review records','https://github.com/jush-ua/CSST-106/blob/main/examples/lab06_custom/curation.json')
            with inference:
                model=st.selectbox('Model',['pretrained','custom'],format_func=lambda v:'Pretrained YOLO11n' if v=='pretrained' else 'Custom bottle / cup / phone model')
                st.caption('Confidence 0.25. Small objects and clutter can cause missed or overlapping detections.')
                image=input_image(lab,'Coffee')
                signature=(model,png(image))
                if st.session_state.get('detection_signature')!=signature:
                    st.session_state.pop('detection_result',None)
                    st.session_state['detection_signature']=signature
                if st.button('Detect objects',type='primary'):
                    with st.spinner('Running CPU inference…'):outputs,metrics=run_model(image,model)
                    st.session_state['detection_result']=(outputs,metrics)
                if 'detection_result' in st.session_state:
                    outputs,metrics=st.session_state['detection_result'];st.image(outputs['output_detections.png'],caption='Most recent inference output');st.json(metrics,expanded=False)
                    st.download_button('Download detections',outputs['output_detections.png'],'detections.png','image/png')
                video=st.file_uploader('Short recorded video',type=['mp4','mov','avi'],max_upload_size=25)
                if st.button('Process video'):
                    if video is None:st.warning('Choose a video first.')
                    else:
                        with st.spinner('Processing and verifying video…'):outputs,metrics=run_model(model=model,video=video.getvalue())
                        st.json(metrics);st.download_button('Download processed video',outputs['output_video.mp4'],'detections.mp4','video/mp4')
            return
        image=input_image(lab,'Astronaut' if lab=='01' else 'Coins' if lab=='07' else 'Camera')
        # Store results with the input identity so controls never show unrelated outputs.
        signature=png(image)
        state='result_'+lab
        if st.session_state.get('input_'+lab)!=signature:st.session_state.pop(state,None);st.session_state['input_'+lab]=signature
        if lab=='01':
            h,w=image.shape[:2];st.write({'height':h,'width':w,'channels':3,'order':'BGR'})
            with st.form('image_operations'):
                a,b=st.columns(2);row=a.number_input('Pixel row',0,h-1,h//2);col=b.number_input('Pixel column',0,w-1,w//2)
                color=st.color_picker('New pixel colour','#ff0000')
                a,b=st.columns(2);cropw=a.number_input('Crop width',1,w,max(1,w//2));croph=b.number_input('Crop height',1,h,max(1,h//2))
                a,b=st.columns(2);width=a.number_input('Resize width',1,1024,max(1,w//2));height=b.number_input('Resize height',1,1024,max(1,h//2))
                if st.form_submit_button('Apply image operations',type='primary'):
                    out=manipulate(image,row=row,col=col,bgr=tuple(int(color[i:i+2],16) for i in (5,3,1)),roi=(0,0,cropw,croph),size=(width,height))
                    st.session_state[state]=(out,{'pixel_before':image[row,col].tolist(),'pixel_after':out['edited'][row,col].tolist(),'rotation':'90 degrees clockwise'})
        elif lab=='02':
            with st.form('edge_controls'):
                blur=st.select_slider('Gaussian kernel',[1,3,5,7,9],value=3)
                low=st.slider('Canny low',0,254,100);high=st.slider('Canny high',1,255,200)
                if st.form_submit_button('Compare edge detectors',type='primary'):
                    out,_=edges(image,blur,low,high);st.session_state[state]=(out,{'blur':blur,'canny_low':low,'canny_high':high,'canny_edge_pixels':int(np.count_nonzero(out['canny']))})
        elif lab=='03':
            clip=st.slider('CLAHE clip limit',.1,10.,2.,.1);tiles=st.slider('Tiles per axis',2,16,8);colour=st.checkbox('Process YUV luminance',False)
            if st.button('Compare contrast methods',type='primary'):
                out,channels=contrast(image,clip,tiles,colour)
                fig,axes=plt.subplots(1,len(channels),figsize=(12,3),squeeze=False)
                for ax,(name,a) in zip(axes[0],channels.items()):ax.plot(np.bincount(a.ravel(),minlength=256));ax.set(title=name,xlabel='Intensity',ylabel='Pixels')
                fig.tight_layout();buffer=io.BytesIO();fig.savefig(buffer,format='png');plt.close(fig)
                st.session_state[state]=(out,{'clip_limit':clip,'tiles':tiles,'luminance_only':colour});st.session_state['histogram']=buffer.getvalue()
            if 'histogram' in st.session_state and state in st.session_state:st.image(st.session_state['histogram'],caption='Intensity histograms',width='stretch')
        elif lab=='04':
            second=st.file_uploader('Second image (optional)',type=['jpg','jpeg','png'],max_upload_size=10)
            other=prepare_image(second.getvalue()) if second else cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE)
            st.caption('Without a second upload, matching uses a 90-degree rotated copy.')
            threshold=st.number_input('SURF Hessian threshold',100,2000,400);upright=st.checkbox('Upright SURF');ratio=st.slider('Ratio threshold',.1,.95,.75,.05)
            if st.session_state.get('second_signature')!=png(other):st.session_state.pop(state,None);st.session_state['second_signature']=png(other)
            if st.button('Compare SURF, SIFT and ORB',type='primary'):
                with st.spinner('Running the nonfree SURF worker…'):out,rows=run_features(image,other,threshold,upright,ratio)
                st.session_state[state]=(out,{'comparisons':rows})
        elif lab=='07':
            classical,semantic=st.tabs(['Classical segmentation','Semantic segmentation'])
            with classical:
                h,w=image.shape[:2];a,b=st.columns(2);row=a.number_input('Seed row',0,h-1,h//2);col=b.number_input('Seed column',0,w-1,w//2)
                tolerance=st.slider('Seed intensity tolerance',0,255,15);fraction=st.slider('Watershed marker fraction',.1,.9,.45,.05)
                block=st.select_slider('Adaptive block size',[3,9,15,25,51,81],value=25);constant=st.slider('Adaptive constant C',-20,30,8);invert=st.checkbox('Dark objects as foreground')
                if st.button('Compare segmentation methods',type='primary'):
                    out,_,metrics=segmentation(image,(row,col),tolerance,block,constant,fraction,invert,4);st.session_state[state]=(out,metrics)
            with semantic:
                if st.button('Label every pixel with DeepLab',type='primary'):
                    with st.spinner('Running CPU semantic segmentation…'):outputs,metrics=run_model(image,semantic=True)
                    st.session_state['semantic_result']=(signature,outputs,metrics)
                record=st.session_state.get('semantic_result')
                if record and record[0]==signature:
                    _,outputs,metrics=record;st.image(outputs['output_overlay.png'],caption='Semantic class overlay');st.json(metrics)
                    st.download_button('Download class-ID mask',outputs['output_labels.png'],'labels.png','image/png')
        if state in st.session_state:
            out,metrics=st.session_state[state];results(lab,out,metrics)
        with st.expander('Completed analysis and saved comparisons'):reference('lab'+lab)
        st.text_area('Observations for this session',key='notes_'+lab)
        st.download_button('Download observations',st.session_state.get('notes_'+lab,''),f'lab{lab}-observations.txt','text/plain')
    except Exception as exc:
        st.error(str(exc))


if __name__=='__main__':main()
