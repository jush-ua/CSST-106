# Online deployment

The GitHub Pages entry site is published at https://jush-ua.github.io/CSST-106/.
The public interactive Python app is deployed at https://csst106-vision-laboratory.streamlit.app/ on Streamlit Community Cloud. The verified URL in assets.json supplies the Pages Open app button.

## Hosted features

- Labs 01-04: image operations, edge/contrast comparisons and actual nonfree SURF/SIFT/ORB matching.
- Lab 05: completed PCA results, eigenfaces, prediction/error galleries and the digital PDF.
- Lab 06: pretrained/custom YOLO image and short-video inference, dataset provenance and completed training/evaluation.
- Lab 07: classical processing and DeepLab inference, plus saved quantitative comparisons.
- Temporary session downloads and observations; no shared visitor file browser.

Training, dataset modification and the Windows camera interface remain in the local app.
Images are limited to 10 MB and 40 million source pixels, then resized to at most 1,024 pixels on the longest side.
Video is limited to 25 MB and 300 frames. A single expensive inference request runs at a time.
Inference uses separate CPU worker processes so model memory is released after each request.
Uploads and intermediate files are deleted when processing finishes, including failed requests.
The most recent three comparison ZIPs stay in the visitor's session memory until it ends or is cleared.

## Runtime assets

The demo-assets-v1 GitHub Release contains the trained custom YOLO weights and a pinned OpenCV/opencv_contrib 4.12.0 nonfree runtime for CPython 3.11 Linux x86-64.
Their URLs and SHA-256 checksums are recorded in assets.json. Downloads are verified before use.
The Linux runtime is built in manylinux2014 using GitHub Actions and runs in a separate NumPy 1.26.4 environment.
OpenCV and third-party licence notices accompany it. See THIRD_PARTY_SOURCES.md for library and dataset sources.
No raw training images or individual annotation files are added to the Release.

## Streamlit Community Cloud setup

1. Sign in at https://share.streamlit.io/ and connect the GitHub account that can access jush-ua/CSST-106.
2. Create a public app from repository jush-ua/CSST-106, branch main, entry point cloud/app.py.
3. In Advanced settings, select Python 3.11. Dependencies are specified in cloud/requirements.txt and packages.txt.
4. Deploy, then verify all seven pages and actual SURF, custom YOLO and DeepLab inference.
5. Record the verified HTTPS app URL as app_url in deployment/assets.json and commit it. The Pages workflow adds the Open app button automatically.

The free host can sleep during inactivity and has memory/CPU limits. Temporary session data is not persistent.
The hosted entry point uses temporary storage and does not need the Windows D: drive or local datasets.
Local Launch.cmd and start.ps1 continue to bind the Windows app to 127.0.0.1.

## Reproduce checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_hosted.py -q
.\.venv\Scripts\python.exe ci/build_pages.py
.\.venv\Scripts\python.exe -m streamlit run cloud/app.py --server.address 127.0.0.1 --server.port 8502
```

The Verify hosted demo workflow tests a clean Linux environment, actual runtime downloads and inference, and records peak memory and resolved Python dependencies.

## Verified deployment package

The Pages site is live. The Linux runtime build and hosted integration workflow passed, including real SURF matching, pretrained/custom YOLO image inference, decoded video output and DeepLab segmentation. The recorded maximum worker resident set was 709,520 KiB. All 41 local regression tests passed. Linux dependency versions from that successful run are pinned through hosted-linux-requirements.txt. The public Streamlit deployment is verified. All seven pages were tested live, including image operations, edge/contrast processing, actual SURF/SIFT/ORB, PCA/PDF availability, pretrained and custom YOLO, a 12-frame video with 12 decoded output frames, classical segmentation and DeepLab output. The sharing setting is public. The Pages Open app button points to the deployed app.
