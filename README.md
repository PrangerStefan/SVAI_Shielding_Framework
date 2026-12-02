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
    python smoke_test.py          # about a minute: builds a maze, exports the model, computes a shield
    python complete_script.py     # the script from the lecture: shielded training, takes a few minutes

## Contents

- `assignment/` the assignment sheet
- `workspace/` your working directory: `smoke_test.py`, `complete_script.py`
- `tempest/`, `tempestpy/`, `minigridsafe/` the sources that go into the image, see `VERSIONS.md`

There is no display in the container: render environments with `render_mode="rgb_array"` and save the images to files.

## Licences

`tempest/`, `tempestpy/` and `minigridsafe/` keep their own licences, see the `LICENSE` file in each directory (Tempest and tempestpy are GPL).
