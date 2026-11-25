# Installation

The pipeline drives external neuroimaging programs through Nipype. The Python packages
are the easy part; ANTs, SPM12 and ITK-SNAP must be installed separately and be on
`PATH`.

---

## Requirements

| Component | Needed for | Notes |
|---|---|---|
| Python 3.9 or newer | everything | Developed on 3.12 |
| **ANTs** | stages 1, segment and 2 | Registration, brain extraction and N4 bias correction |
| **MATLAB and SPM12** | stage 1 | Realignment and optional smoothing |
| **ITK-SNAP** | stage segment | Manual tracing |
| FireANTs and a CUDA GPU | stage segment with `--drawing_template v4` | Normally supplied by a container; see step 5 |
| BrainstemNavigator | stage segment with `--drawing_template v4` | Atlas files, downloaded once to build the midbrain prior; see step 8 |

Hardware: at least 16 GB of RAM (32 GB recommended), 8 or more cores, and plenty of
disk, since the Nipype work directory is far larger than the outputs. A CUDA GPU is
needed only for the V4 drawing template, and `--drawing_template naive` avoids it.

The figure scripts in `workflow/figures/` and the checks in `tests/` need only the
Python packages.

---

## 1. Python environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

or with conda:

```bash
conda create -n neuromelanchor python=3.12 && conda activate neuromelanchor
pip install -r requirements.txt
```

`requirements.txt` is pinned from the environment used for the September 2026 runs.
It deliberately leaves out `fireants` and `torch`; see step 5.

## 2. ANTs

Install from https://github.com/ANTsX/ANTs, then:

```bash
export ANTSPATH=/path/to/ants/bin
export PATH=$ANTSPATH:$PATH
antsRegistration --version
```

The pipeline checks for `antsRegistration` at startup and refuses to run without it,
rather than failing hours in.

## 3. MATLAB and SPM12

Install SPM12 and add it to the MATLAB path. The pipeline checks for `matlab` on
`PATH` before Stage 1. If Nipype does not find SPM, set:

```bash
export MATLAB_CMD="matlab -nodesktop -nosplash"
```

## 4. ITK-SNAP

Install from https://www.itksnap.org and make sure `itksnap` is on `PATH`; the
pipeline launches it directly for `--stage segment`.

## 5. FireANTs (optional, for the V4 drawing template)

The template builders need [FireANTs](https://github.com/rohitrango/fireants) and a
CUDA-capable `torch`. FireANTs is not included in this repository; install it yourself
with one of the options below. Rather than installing it into the pipeline environment,
the pipeline looks for a container and runs the builder inside it. At startup it tries,
in order:

1. `fireants.sif` in `--project_root` with `singularity`
2. `fireants.sif` in `--project_root` with `apptainer`
3. a local `fireants` Docker image

If none is found it warns and falls back to the current Python interpreter.

**Option A: Docker image, then a Singularity/Apptainer image (recommended on a cluster).**
Build the image from the FireANTs repository's own Dockerfile (needs Docker and the NVIDIA
Container Toolkit), then convert it into `fireants.sif` in your `--project_root`:

```bash
git clone https://github.com/rohitrango/fireants
cd fireants
docker buildx build -t fireants -f docker/Dockerfile .
singularity build /path/to/NeuroMelAnchor/fireants.sif docker-daemon://fireants:latest
```

Use `docker/Dockerfile-cu118` instead if the GPU driver supports only CUDA 11.8. With
Docker alone, stop after the `docker buildx build` step: the pipeline finds the `fireants`
image itself. The image is about 4 GB; it is ignored by `.gitignore` and must never be
committed.

**Option B: pip, without a container.** In the environment that runs the pipeline:

```bash
pip install fireants==1.5.0 torch==2.12.0
```

The PyPI package leaves out FireANTs' optional fused CUDA operations, so it is slower and
uses more GPU memory; see the FireANTs README to build them.

To skip FireANTs entirely, use `--drawing_template naive`.

## 6. TemplateFlow

MNI references are fetched through TemplateFlow on first use. If the default cache is
not writable, set:

```bash
export TEMPLATEFLOW_HOME=/path/to/templateflow
```

## 7. Generate the 0.5 mm MNI reference

Needed by `--hires` and by the V4 drawing template. It is derived, so it is not committed:

```bash
python workflow/scripts/resample_mni_reference.py \
    --out-dir resources/tpl-MNI152NLin2009cAsym
```

## 8. Build the midbrain prior

Needed by the V4 drawing template, which crops every subject to it. It is made from
BrainstemNavigator, whose licence does not allow sharing files derived from it, so it is not in
the repository. Download BrainstemNavigator from NITRC
(<https://www.nitrc.org/projects/brainstemnavig>; non-commercial research use only), then:

```bash
python workflow/scripts/make_midbrain_prior.py \
    --brainstem-navigator /path/to/BrainstemNavigatorv1.0/1.0/2a.BrainstemNucleiAtlas_MNI/labels_thresholded_binary_0.35 \
    --out resources/tpl-MNI152NLin2009cAsym/HarvardOxford/Midbrain.nii.gz
```

Both files are listed in `.gitignore`. See
[../resources/README.md](../resources/README.md#files-to-build-after-cloning).

---

## Verify the installation

```bash
pip install pytest
cd tests && python -m pytest
```

These checks need none of the external software. They confirm that the repository is
intact, the scripts parse, the resources are in place and the numeric helpers behave.
Passing them does **not** show that ANTs, SPM and ITK-SNAP are installed correctly;
for that, run one subject:

```bash
python workflow/scripts/neuromelanchor_pipeline.py \
  --project_root . --design_dir /path/to/bids --output_root ./outputs \
  --work_dir /path/to/work --stage 1 --test
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ANTs not found on path` | Export `ANTSPATH` and add it to `PATH` |
| `Matlab not found on path` | Put MATLAB on `PATH` and check that SPM12 is on the MATLAB path |
| `ITK-SNAP not found on PATH` | Install ITK-SNAP, or run a stage other than `segment` |
| TemplateFlow download failures | Set `TEMPLATEFLOW_HOME` to a writable path |
| `0.5mm MNI reference not found` | Run step 7 |
| `Midbrain prior not found` | Run step 8 |
| `No module named fireants` | Provide a container, install fireants and torch, or use `--drawing_template naive` |
| Out of memory during registration | Lower `--n_procs`; ITK threads are capped at `min(n_procs, 8)` |

Next: [DATA_SPECIFICATION.md](DATA_SPECIFICATION.md), then [USAGE.md](USAGE.md).
