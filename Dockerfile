# Tempest + tempestpy + MinigridSafe for the shielding assignment.
#
#   docker build -t shielding .
#   docker run -it --rm -v "$(pwd)/workspace:/workspace" shielding
#
# Building takes a while (Tempest is compiled from source). Set the number of
# compile threads with --build-arg no_threads=<n>, but mind the RAM: roughly 2 GB per thread.
ARG BASE_IMAGE=movesrwth/storm-dependencies:latest
FROM ${BASE_IMAGE}

ARG no_threads=4
ARG build_type=Release

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends ninja-build python3 python3-dev python3-venv \
 && rm -rf /var/lib/apt/lists/*

# 1. Tempest. Source and build tree have to stay together at this path.
WORKDIR /opt/tempest
COPY tempest/ .
# STORM_PORTABLE: no -march=native, so the image also runs on a different CPU than it was built on.
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=${build_type} \
        -DSTORM_PORTABLE=ON \
        -DSTORM_USE_LTO=OFF \
        -DSTORM_BUILD_TESTS=OFF \
 && cmake --build build -j "${no_threads}" --target all \
 && ln -s /opt/tempest/build/bin/tempest /usr/local/bin/tempest

# 2. Python environment and tempestpy, built against the Tempest above.
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN --mount=type=bind,source=tempestpy,target=/src,rw \
    pip install -v /src \
        --config-settings=cmake.define.STORM_DIR_HINT=/opt/tempest/build \
        --config-settings=cmake.define.STORMPY_ALLOW_STORM_FETCH=OFF \
        --config-settings=cmake.define.STORM_STRICT=OFF \
        --config-settings=cmake.build-type=${build_type} \
        --config-settings=cmake.define.CMAKE_BUILD_PARALLEL_LEVEL="${no_threads}"

# 3. MinigridSafe and the training libraries (CPU-only PyTorch).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY minigridsafe/ /opt/minigridsafe/
RUN pip install --no-cache-dir -e /opt/minigridsafe "scipy>=1.15" sb3-contrib matplotlib pandas

WORKDIR /workspace
CMD ["bash"]
