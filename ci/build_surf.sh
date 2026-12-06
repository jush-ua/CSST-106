#!/usr/bin/env bash
set -euo pipefail
PY=/opt/python/cp311-cp311/bin/python
"$PY" -m pip install 'numpy==1.26.4' 'cmake==3.31.6' 'ninja==1.11.1.3'
export PATH="/opt/python/cp311-cp311/bin:$PATH"
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv.git /tmp/opencv
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv_contrib.git /tmp/opencv_contrib
cmake -S /tmp/opencv -B /tmp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DOPENCV_ENABLE_NONFREE=ON \
  -DOPENCV_EXTRA_MODULES_PATH=/tmp/opencv_contrib/modules \
  -DBUILD_LIST=core,imgproc,imgcodecs,features2d,flann,xfeatures2d,python3,python_bindings_generator \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_apps=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF \
  -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF \
  -DWITH_LAPACK=OFF -DWITH_ITT=OFF -DWITH_OPENEXR=OFF -DWITH_JPEG=OFF \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_AVIF=OFF \
  -DWITH_PNG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
  -DCPU_BASELINE=SSE2 -DCPU_DISPATCH= \
  -DOPENCV_PYTHON_SKIP_DETECTION=ON -DPYTHON_DEFAULT_AVAILABLE=ON \
  -DPYTHON_DEFAULT_EXECUTABLE="$PY" -DPYTHON3_EXECUTABLE="$PY" \
  -DPYTHON3INTERP_FOUND=ON -DPYTHON3LIBS_FOUND=ON \
  -DPYTHON3_VERSION_MAJOR=3 -DPYTHON3_VERSION_MINOR=11 \
  -DPYTHON3_VERSION_STRING="$("$PY" -c 'import platform;print(platform.python_version())')" \
  -DPYTHON3_INCLUDE_PATH="$("$PY" -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
  -DPYTHON3_PACKAGES_PATH=/tmp/runtime \
  -DPYTHON3_NUMPY_INCLUDE_DIRS="$("$PY" -c 'import numpy;print(numpy.get_include())')"
cmake --build /tmp/build --parallel 2
mkdir -p /tmp/runtime /io/dist
find /tmp/build/lib -name 'cv2*.so' -exec cp '{}' /tmp/runtime/ \;
cp /tmp/opencv/LICENSE /tmp/runtime/OPENCV-LICENSE.txt
cp /tmp/opencv_contrib/LICENSE /tmp/runtime/OPENCV-CONTRIB-LICENSE.txt
PYTHONPATH=/tmp/runtime "$PY" -c 'import cv2; print(cv2.__version__); cv2.xfeatures2d.SURF_create(400)'
tar -C /tmp/runtime -czf /io/dist/surf-cp311-manylinux2014-x86_64.tar.gz .
cd /io/dist
sha256sum surf-cp311-manylinux2014-x86_64.tar.gz > surf.sha256
