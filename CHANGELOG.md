# Changelog

## November 2026: contrast map smoothing

- **The contrast map is smoothed before it is restricted to the search region.** It used to be
  set to zero outside the region first, so the `--seed_cnr_fwhm` smoothing averaged the voxels
  near the region's edge with those zeros and pulled their ratio towards zero. The map is now
  computed over the whole image, smoothed there, and then restricted to the region.
  `Subject_CNR_Map_Smoothed.nii.gz` is zero outside the region, with no blurred margin.
- **Nothing else in the pipeline changes.** The CP reference, the thresholds, the component
  filter, the closing, the outputs and their formats are as before. The NM mask, the core-rim
  mask and the scores built on them follow the new map, so they differ from those of earlier
  runs; rerun Stage 2 to update them. On two BioGen 7T subjects the new NM masks overlap the old
  ones with a DICE of 0.85 to 0.92.

## November 2026: atlas licences, SNc wording and removals

- **Atlas licences.** Every file in `resources/` was checked against its upstream licence.
  CIT168 (CC BY 4.0), the NMS-SNc atlas (GNU AGPL v3), the Harvard-Oxford brainstem mask
  (CC BY-SA 4.0) and the MNI template (a copyright notice) may be redistributed and stay.
  `resources/README.md` now gives each file's source, licence and the changes made to it,
  `NMS_prob/NOTICE.md` records the change made to the NMS file, and
  `LICENSE_MNI152NLin2009cAsym.txt` carries the MNI copyright notice. The NMS-SNc atlas was
  credited to Cassidy et al.; it is by Safai et al. (2020).
- **The BrainstemNavigator priors are removed.** `HarvardOxford/Midbrain.nii.gz` and
  `HarvardOxford/Brainstem_Midbrain.nii.gz` were made from BrainstemNavigator, whose licence
  does not allow sharing files derived from it. The V4 drawing template needs `Midbrain.nii.gz`,
  so it is now built once after cloning from your own copy of BrainstemNavigator
  ([docs/INSTALL.md](docs/INSTALL.md), step 8), and the script stops with `Midbrain prior not
  found` before the V4 build when it is missing. `.gitignore` excludes both priors and the
  0.5 mm MNI reference, so local builds cannot be committed.
- **`resources/retired_traces/` is removed.** Nothing read the MNI-space tracings of
  2026-03-29 and 2026-07-09.
- **`workflow/tools/` is removed.** `bids_rename.py`, `prepare_biogen_3t.py`,
  `mp2rage_uniden.py`, `mp2rage_uniden_batch.sh`, `fit_r2star.py` and `make_brainstem_mask.py`
  are deleted. The two that the pipeline depends on move to `workflow/scripts/`:
  `resample_mni_reference.py`, for the 0.5 mm MNI reference, and `make_midbrain_prior.py`.
- **SNc instead of SN.** The documentation, help texts, log and error messages, QC figure
  titles and the ITK-SNAP label now say SNc, the substantia nigra pars compacta, wherever they
  mean the NM-defined region that is traced and segmented. SN stays where the whole substantia
  nigra is meant. File names are unchanged (`Native_SN_Search_Region.nii.gz`, `SN_Mask_QC.json`,
  `SN_Template_V4.nii.gz`, the manual masks' `label-SN`), so existing outputs and manual masks
  still work. Two quoted messages change: `SNc mask missing` and `The seed image and the warped
  SNc trace are not on the same voxel grid`.
- **References.** The README adds the NMS-SNc atlas, the MNI template and TemplateFlow, the
  Harvard-Oxford papers and the BrainstemNavigator papers, and completes the Nakamura et al.
  entry. `docs/DATA_SPECIFICATION.md` cites the MP2RAGE denoising method in place of the removed
  script.
- **Checks.** The tests drop the tools, look for the two moved scripts, and check that the files
  built after cloning are ignored by Git and that the licence notices are in place.

## September 2026

Brings the repository up to date with the pipeline as it is actually run, and reorganizes it.
The previous state of `main` dated from 2026-05-08.

### Pipeline

`workflow/scripts/neuromelanchor_pipeline.py`, previously
`workflow/scripts/BrainHack_NM_Nipype_Pipeline.py`, moves from v2.5.0 to v3.0:

- FireANTs container detection, the V4 midbrain drawing template, and `--rebuild_template`
- `--hires` 0.5 mm re-warping
- `--search_dilation_mm`, which grows the propagated SN tracing before thresholding and writes
  `anat/Native_SN_Search_Region.nii.gz`
- the NM mask is morphologically closed and intersected with the search region
- the NM mask's thresholds, smoothing and component filter are command-line options
  (`--seed_cnr_floor`, `--seed_cnr_percentile`, `--seed_min_cluster_voxels`,
  `--seed_components_to_keep`, `--seed_cnr_fwhm`, `--seed_slice_fill`)
- `--seed_image raw` builds the mask from the run without bias correction, and `--trace_route t1`
  brings the traces to NM space through the stage 1 transforms instead of a stage 2 registration
- the NM mask is also written in the subject's T1 space (`anat_T1w/`), controlled by
  `--t1_interp`, `--t1_seed_res` and `--skip_t1_outputs`
- core-rim masking, and comparisons against the CIT168 probabilistic and NMS probabilistic
  atlases
- a `group_qc` stage with per-subject dashboards, an output manifest, group plots, accuracy
  and contour figures, an NM-blind control and a statistics table
- `--nm_input combo|echo`, `--drawing_template v4|naive`, and `--dataset` for datasets whose
  file names differ
- the run log records the settings, the script path and the full command line

**Results from v3.0 are not directly comparable with earlier ones**, because the closing step
changes the NM mask even at default settings.

### Other changes in behaviour

- `Automated_Setup.itksnap` is written to `<output_root>/` instead of into the repository
- two unused helpers were removed from the pipeline (`combine_downstream_inverse` and
  `binarize_mask`)
- group QC moved out of the pipeline into `workflow/qc/group_qc.py`, which the pipeline still
  runs after Stage 2 (skip with `--skip_group_qc`) and which also runs on its own; group files
  now go to `<output_root>/group_qc/`
- poster-only outputs were dropped (the single-slice contour strip, the single-subject
  histogram, and the transparent PNG and SVG copies); the evaluation figures and tables were
  renamed from `Poster_*` to `Group_QC_*` and are saved as PNG like the other group plots
- the accuracy figure no longer stops group QC when a paired test sees only tied values
- the wording of some QC flag messages and figure titles changed

### Structure

| Before | Now |
|---|---|
| `workflow/scripts/BrainHack_NM_Nipype_Pipeline.py` | `workflow/scripts/neuromelanchor_pipeline.py` |
| `Template_Builder.py`, and its v2, V3 and V4 revisions | `workflow/scripts/template_builder.py` |
| `Template_Builder_Native_V1.py`, `Native_Template_Builder_Preparation.py` | `workflow/scripts/template_builder_native.py` and `native_template_prep.py`, both experimental |
| loose scripts in `Extra_Functions/` and `Scripts/`, including the BioGen 3T preparation | `workflow/tools/`, each with a command line |
| mask comparison figure script | `workflow/figures/` |
| poster figure scripts | dropped |
| two `requirements.txt` files | one at the repository root |

- Superseded pipeline and builder revisions were dropped. The original March pipeline and the
  modular refactor are kept in `legacy/`.
- Site-specific absolute paths are gone: resource defaults resolve from each script's own
  location, and output paths are arguments.
- Added the midbrain, NMS probabilistic SNc and MNI references under `resources/`, and moved
  retired tracings to `resources/retired_traces/`.
- Added `tests/`, `config/example_cohort.yaml`, and a rewritten `docs/`.
- `SimpleITK` and `scikit-image` are now pinned; both were imported but missing from the
  requirements.
