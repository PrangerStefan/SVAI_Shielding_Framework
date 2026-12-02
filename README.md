# Shielding assignment: Tempest, tempestpy, MinigridSafe

Everything runs in Docker, on Linux, macOS and Windows (Docker Desktop with the WSL 2 backend).
The assignment sheet is in `assignment/`.

## 1. Build the image (once)

    docker build -t shielding --build-arg no_threads=4 .

Tempest is compiled from source, which takes a while. Use as many threads as your RAM allows (about 2 GB per thread).
Give Docker enough memory (at least 6 GB; Docker Desktop: Settings, Resources).

## 2. Run

Linux / macOS:

    docker run -it --rm -v "$(pwd)/workspace:/workspace" shielding

Windows (PowerShell):

    docker run -it --rm -v "${PWD}/workspace:/workspace" shielding

Your files live in `workspace/` on your machine and are visible in the container under `/workspace`.
Edit them with your usual editor outside the container. Files written in the container (`model.prism`, plots, ...) show up in `workspace/`.

## 3. Check the installation

    cd /workspace
    tempest --version
    python smoke_test.py          # a few seconds: builds a maze, exports the model, computes a shield
    python complete_script.py     # the script from the lecture: shielded training, about a minute or two

## Alternative: install locally (without Docker)

This follows the installation guide on tempest-synthesis.org, using the sources in this repository (Linux, macOS, or Windows inside WSL 2). Tempest is compiled from source, so expect the same build time as for the image.

1. Install the Storm build dependencies for your system:
   https://www.stormchecker.org/documentation/obtain-storm/dependencies.html
   You also need Python 3.10 or newer with `venv` and `pip`, and CMake and Ninja.

2. Build Tempest (use as many threads as your RAM allows, about 2 GB per thread):

        cmake -S tempest -B tempest/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTORM_BUILD_TESTS=OFF
        cmake --build tempest/build -j 4

   The binary is `tempest/build/bin/tempest`; add `tempest/build/bin` to your `PATH` to call it as `tempest`.

3. Create a virtual environment and install tempestpy against that build:

        python3 -m venv env
        source env/bin/activate
        CMAKE_BUILD_PARALLEL_LEVEL=4 pip install ./tempestpy \
            --config-settings=cmake.define.STORM_DIR_HINT="$(pwd)/tempest/build" \
            --config-settings=cmake.define.STORMPY_ALLOW_STORM_FETCH=OFF \
            --config-settings=cmake.define.STORM_STRICT=OFF

   `STORM_STRICT=OFF` is needed because the sources here are a snapshot without git history, so the pinned Tempest commit cannot be checked.

4. Install MinigridSafe and the training libraries:

        pip install torch --index-url https://download.pytorch.org/whl/cpu
        pip install -e ./minigridsafe "scipy>=1.15" sb3-contrib matplotlib pandas

5. Check the installation as in section 3, from the `workspace/` directory (with the environment activated and `tempest` on your `PATH`).

## Contents

- `assignment/` the assignment sheet
- `workspace/` your working directory: `smoke_test.py`, `complete_script.py`
- `tempest/`, `tempestpy/`, `minigridsafe/` the sources that go into the image, see `VERSIONS.md`

There is no display in the container: render environments with `render_mode="rgb_array"` and save the images to files.

## Licences

`tempest/`, `tempestpy/` and `minigridsafe/` keep their own licences, see the `LICENSE` file in each directory (Tempest and tempestpy are GPL).
