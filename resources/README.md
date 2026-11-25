# Resources

Atlas priors and template references read by the pipeline. Paths below are
relative to `resources/tpl-MNI152NLin2009cAsym/` and are resolved from
`--project_root`, so `--project_root` must point at a checkout of this repository.

| File | Used by | Purpose |
|---|---|---|
| `HarvardOxford/Brainstem.nii.gz` | Stage 1 (required) | Weighting mask that focuses the T1→MNI SyN registration on the brainstem |
| `CIT168/SNc.nii.gz` | Stage 2 | Binary atlas SNc, warped to native space as the atlas comparison mask and as the anchoring source |
| `CIT168_prob/CIT168toMNI152-2009c_prob_0006.nii.gz` | Stage 2 | Default probabilistic SNc atlas (`ProbCIT` QC method) |
| `NMS_prob/NMS_Snc_prob.nii.gz` | Stage 2 | Neuromelanin-sensitive SNc atlas (`NMS` QC method) |
| `MNI152NLin2009cAsym_res-1_desc-brain_T1w.nii.gz` | reference | 1 mm MNI brain, mirrored from TemplateFlow for convenience; the pipeline reads its own copy from TemplateFlow |

The remaining `CIT168_prob/` volumes are the rest of the CIT168 probabilistic atlas and maps
made from it (see [Licences](#licences)); only volume 0006 (SNc) is read by the pipeline.

`NMS_Snc_prob.nii.gz` is a binary mask, because the upstream atlas is distributed already
thresholded at a probability of 0.5, and it is on the FSL MNI152 1 mm grid rather than the
MNI152NLin2009cAsym grid of the other files. The pipeline uses it as it is.

The SNc and CP tracing is not a resource: it is drawn once per dataset with `--stage segment`
and saved in `<output_root>/manual_trace_v4/`.

## Files to build after cloning

Two files the pipeline needs are not in the repository. Build them once, into this directory.
Both are listed in `.gitignore`, so they cannot be committed by mistake.

| File | Needed by | Not stored because |
|---|---|---|
| `MNI152NLin2009cAsym_res-05_desc-brain_T1w.nii.gz` | `--hires` and the V4 drawing template | It is derived and 30 MB |
| `HarvardOxford/Midbrain.nii.gz` | The V4 drawing template (and the experimental native-space builder) | It is made from BrainstemNavigator, whose licence does not allow sharing files derived from it |

**The 0.5 mm MNI reference.** `resample_mni_reference.py` fetches the 1 mm MNI brain from
TemplateFlow and B-spline resamples it onto a 0.5 mm grid with the same origin and direction:

```bash
python workflow/scripts/resample_mni_reference.py --out-dir resources/tpl-MNI152NLin2009cAsym
```

**The midbrain prior.** Download BrainstemNavigator from NITRC
(<https://www.nitrc.org/projects/brainstemnavig>), which means accepting its licence, then run:

```bash
python workflow/scripts/make_midbrain_prior.py \
  --brainstem-navigator /path/to/BrainstemNavigatorv1.0/1.0/2a.BrainstemNucleiAtlas_MNI/labels_thresholded_binary_0.35 \
  --harvard-oxford-brainstem resources/tpl-MNI152NLin2009cAsym/HarvardOxford/Brainstem.nii.gz \
  --out resources/tpl-MNI152NLin2009cAsym/HarvardOxford/Midbrain.nii.gz \
  --out-combined resources/tpl-MNI152NLin2009cAsym/HarvardOxford/Brainstem_Midbrain.nii.gz
```

It takes the union of 20 midbrain nuclei labels, fills each axial slice with its convex hull
and closes the result. The second output, `Brainstem_Midbrain.nii.gz`, adds the Harvard-Oxford
brainstem to it; nothing reads it, so `--harvard-oxford-brainstem` and `--out-combined` can be
left out. Despite the directory name, both files come from BrainstemNavigator.

## Licences

The atlases and templates keep their own licences; the repository's MIT licence does not cover
them.

| Files | Source | Licence | Changes |
|---|---|---|---|
| `CIT168_prob/CIT168toMNI152-2009c_prob.nii.gz`, `CIT168_prob/labels.txt` | CIT168 Reinforcement Learning atlas v1.1.0 by W. M. Pauli, A. N. Nili and J. M. Tyszka (Pauli et al., 2018), from its `MNI152-Nonlin-Asym-2009c` folder at <https://osf.io/jkzwp/> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | None: identical to the release |
| The other `CIT168_prob/` files and `CIT168/SNc.nii.gz` | Made from `CIT168toMNI152-2009c_prob.nii.gz` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `_prob_0000` to `_prob_0015` are its 16 volumes, one per file. `striatum_prob` is the voxelwise maximum of Pu, Ca and NAC; `VTA_SNc_prob` of SNc and VTA; `VTA_SNc_SNr_prob` of SNc, SNr and VTA. The `striatum_hemi-*` and `vtasnc_hemi-*` files split `striatum_prob` and `VTA_SNc_prob` at x = 0. `CIT168/SNc.nii.gz` holds the voxels where SNc is the most probable of the 16 structures, with a probability above 0.25 |
| `NMS_prob/NMS_Snc_prob.nii.gz` | NMS-SNc atlas by A. Safai and colleagues (Safai et al., 2020), <https://github.com/apoorvasafai/NMS-SNc-atlas>; its README is kept as `NMS_prob/UPSTREAM_README.md` | GNU AGPL v3, in `NMS_prob/LICENSE` | The left and right files of the release added into one volume; see `NMS_prob/NOTICE.md` |
| `HarvardOxford/Brainstem.nii.gz` | Harvard-Oxford subcortical atlas, from the Harvard Center for Morphometric Analysis, as distributed with FSL (Smith et al., 2004) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), so this file is shared under CC BY-SA 4.0 as well | Label 8 (brain stem) of `HarvardOxford-sub-maxprob-thr25-1mm`, dilated twice with `scipy.ndimage.binary_dilation` |
| `MNI152NLin2009cAsym_res-1_desc-brain_T1w.nii.gz` | ICBM 2009c nonlinear asymmetric template (Fonov et al., 2009, 2011), from TemplateFlow (Ciric et al., 2022) | Permissive, provided the copyright notice stays with every copy: `LICENSE_MNI152NLin2009cAsym.txt` | None: the TemplateFlow file, saved again with SimpleITK |

The files built after cloning carry the licences of what they are made from. The 0.5 mm MNI
reference is made from the MNI template, and the midbrain prior from BrainstemNavigator. The
BrainstemNavigator licence allows use for non-commercial research only, forbids sharing the atlas
or anything derived from it outside your organization, and asks that published results that
used it cite its papers.

The full references for every citation above, BrainstemNavigator's included, are in the
[README](../README.md#references).
