# NeuroMelAnchor

### Subject-specific, neuromelanin-guided localization of the substantia nigra pars compacta

---

## Overview

NeuroMelAnchor is a Nipype pipeline for subject-specific localization and
segmentation of the substantia nigra pars compacta (SNc) using neuromelanin-sensitive MRI
(NM-MRI). It combines an atlas-based prior with each subject's own neuromelanin
contrast to improve anatomical specificity when defining this small midbrain
structure.

Accurate delineation of the SNc matters for research on dopaminergic systems,
including learning, motivation, aging and mental health. Atlas-based approaches
provide convenient region definitions, but inter-individual anatomical variability
limits them, and the limitation is worst for small subcortical nuclei. NM-MRI
provides contrast related to dopaminergic neurons, so localization can be guided by
signal present in each individual brain (Berman et al., 2022; Coulombe et al., 2021;
Nakamura et al., 2018).

The workflow preprocesses and normalizes NM scans, builds a study-specific midbrain
template, takes a single manual tracing of SNc and cerebral peduncle (CP) on that
template, projects the tracing back into each subject's native NM space, and refines
it there using contrast against the CP (Cassidy et al., 2019; Wengler et al., 2020).
A built-in evaluation stage measures agreement between the resulting masks and the
available references: manual tracings when provided, atlas-derived masks otherwise.

## Background

NeuroMelAnchor was started at Brainhack Western 2026, where it won the Excellence in
Innovation award. It has since been developed substantially, mostly by Sam Marshall
(@smarsh127), with input from Dr. Bruce Morton. Dylan Dinesh wrote the first documentation
set and a modular refactor of the early pipeline, and rizviwazeen pinned the original Python
environment. The repository is maintained by Erfan Zarenia.

---

## Method summary

The shape prior and the intensity evidence come from different places. The prior
comes from a group-level template on which SNc and CP are traced once. The evidence
comes from each subject's own NM signal, expressed relative to the cerebral peduncle,
which is white matter next to the SN with no neuromelanin. Dividing by the CP
reference removes scanner and subject scaling, so one threshold rule can be applied
to every subject.

The measure is a contrast ratio, (NM - CP) / CP. File names and QC keys call it
"CNR" for historical reasons, but there is no noise term.

Six masks are produced or warped for each subject and compared with each other:

| Method | Origin |
|---|---|
| `NM` | Contrast threshold inside the search region: the warped SNc tracing, optionally grown by `--search_dilation_mm` |
| `Core-rim` | As above, but the eroded core and the boundary rim use different thresholds |
| `Atlas` | CIT168 binary SNc (Pauli et al., 2018) warped to native space |
| `ProbCIT` | CIT168 probabilistic SNc, thresholded in native space |
| `NMS` | Neuromelanin-sensitive probabilistic SNc atlas (Safai et al., 2020), thresholded in native space |
| `Anchored` | CIT168 SNc rigidly re-registered onto the subject's own NM mask |

When `--manual_dir` is given, each is also compared with the subject's manual tracing.

---

## Pipeline stages

| Stage | Flag | What it does |
|---|---|---|
| **1: Forward normalization** | `--stage 1` | Realign the NM acquisitions (SPM), bias correct (N4) and average them; brain-extract the T1; register T1 to MNI (brainstem-weighted SyN) and NM to T1 (rigid); compose the transforms; write registration and motion QC; build the group-average NM template |
| **Segment** | `--stage segment` | Build the FireANTs V4 midbrain drawing template, align it to the group average, and open ITK-SNAP to trace CP (label 1) and SNc (label 2). Done **once per dataset** |
| **2: Inverse normalization** | `--stage 2` | Register each subject to the group template, warp SNc and CP back to native NM space, build the search region, compute the contrast map and NM mask, derive the comparison masks, and score them |
| **Group QC** | `--stage group_qc` | From existing Stage 2 outputs, build per-subject dashboards, output manifests, group plots and summary tables, plus accuracy figures, an NM-blind control and a statistics table when manual masks are available. Runs no registration. The code is `workflow/qc/group_qc.py`, which can also be run on its own |

`--stage all` runs 1, segment, 2 and group QC in order. `--stage 2` also runs group QC, unless
`--skip_group_qc` is given.

---

## Quick start

```bash
pip install -r requirements.txt
python workflow/scripts/resample_mni_reference.py --out-dir resources/tpl-MNI152NLin2009cAsym
python workflow/scripts/make_midbrain_prior.py \
  --brainstem-navigator /path/to/BrainstemNavigator/labels_thresholded_binary_0.35 \
  --out resources/tpl-MNI152NLin2009cAsym/HarvardOxford/Midbrain.nii.gz

python workflow/scripts/neuromelanchor_pipeline.py \
  --project_root /path/to/NeuroMelAnchor \
  --design_dir   /path/to/bids_root \
  --output_root  /path/to/NeuroMelAnchor/outputs \
  --work_dir     /path/to/work \
  --stage all --n_procs 10 --hires
```

The second and third commands build, once, the two resources the repository does not hold: the
0.5 mm MNI reference, and the midbrain prior the V4 drawing template needs, which is made from
your own copy of BrainstemNavigator because its licence does not allow sharing it. See
[resources/README.md](resources/README.md).

`--project_root` must point at a checkout of this repository, because the atlas priors
under `resources/` are resolved relative to it. Try a single subject first with
`--test`. See [docs/USAGE.md](docs/USAGE.md) for every option and
[docs/INSTALL.md](docs/INSTALL.md) for the external software (ANTs, SPM12 with MATLAB,
ITK-SNAP, and a container for FireANTs).

---

## Inputs

BIDS-like, one directory per subject. BioGen naming is shown; `--dataset snit` selects the
other convention.

```
sub-01/
└── anat/
    ├── sub-01_acq-CombEchoNM_run-01_GRE.nii.gz
    ├── sub-01_acq-CombEchoNM_run-02_GRE.nii.gz
    └── sub-01_acq-T1w.nii.gz
```

## Outputs

```
<output_root>/
├── sub-XXX/
│   ├── anat/         NM images, the search region, the NM mask and every comparison mask
│   ├── anat_T1w/     the NM mask in the subject's T1 space
│   ├── transforms/   Stage 1 and anchoring transforms (.h5)
│   ├── cnr/          contrast map, seed diagnostics and all pairwise metrics
│   ├── metrics/      realignment parameters and motion ranges
│   └── qc/           registration overlays, histograms, dashboard and manifest
├── Study-Specific_NM_Template.nii.gz
├── drawing_template/ the V4 template
├── manual_trace_v4/  the SNc and CP tracing, drawn once
├── group_qc/         group plots, summary tables and statistics
└── NeuroMelAnchor_master.log
```

Every file is listed in [docs/DATA_SPECIFICATION.md](docs/DATA_SPECIFICATION.md).

---

## Repository structure

```
workflow/scripts/   the pipeline and the template and resource builders
workflow/qc/        QC reports: subject dashboards and group QC, run after Stage 2
workflow/figures/   a post-hoc mask comparison figure script
workflow/workspace/ ITK-SNAP workspace template
resources/          atlas priors and MNI references, with their licences
config/             example cohort configuration (reference only)
docs/               documentation
legacy/             superseded implementations, kept for provenance
tests/              smoke checks and unit tests
```

See [docs/REPOSITORY_STRUCTURE.md](docs/REPOSITORY_STRUCTURE.md).

---

## Documentation

| Document | Contents |
|---|---|
| [INSTALL.md](docs/INSTALL.md) | Python environment and external software |
| [DATA_SPECIFICATION.md](docs/DATA_SPECIFICATION.md) | Expected inputs and every output produced |
| [USAGE.md](docs/USAGE.md) | Running each stage, the full option reference, and search-region sweeps |
| [WORKFLOW.md](docs/WORKFLOW.md) | What each processing step does and why |
| [MANUAL_SEGMENTATION.md](docs/MANUAL_SEGMENTATION.md) | The ITK-SNAP tracing protocol |
| [EVALUATION.md](docs/EVALUATION.md) | QC metrics, flags, group figures, and how to read them |
| [REPOSITORY_STRUCTURE.md](docs/REPOSITORY_STRUCTURE.md) | Where everything lives |
| [STATUS.md](docs/STATUS.md) | **What is implemented, what is unfinished, and known limitations** |
| [CHANGELOG.md](CHANGELOG.md) | What changed, and when |

New contributors should read `STATUS.md` before `USAGE.md`: several behaviours are
experimental, and the authors' own notes on the thresholding are summarized there.

---

## Checks

```bash
cd tests && python -m pytest
```

These need only the Python packages in `requirements.txt` plus pytest: no ANTs, SPM,
ITK-SNAP, GPU or imaging data. They are smoke checks and unit tests, not a validation
of scientific output; see [tests/README.md](tests/README.md).

---

## References

The atlases and templates in `resources/` are listed with their licences and the changes made to
them in [resources/README.md](resources/README.md). BrainstemNavigator, from which the midbrain
prior is built, asks that published results cite its papers (Bianciardi et al., 2015, 2018;
García-Gomar et al., 2019; Singh et al., 2021), and FSL asks the same for the Harvard-Oxford
atlas (Desikan et al., 2006; Frazier et al., 2005; Goldstein et al., 2007; Makris et al., 2006).

Berman, S., Drori, E., & Mezer, A. A. (2022). Spatial profiles provide sensitive MRI measures of the midbrain micro- and macrostructure. *NeuroImage*, 264, 119660. https://doi.org/10.1016/j.neuroimage.2022.119660

Bianciardi, M., Strong, C., Toschi, N., Edlow, B. L., Fischl, B., Brown, E. N., Rosen, B. R., & Wald, L. L. (2018). A probabilistic template of human mesopontine tegmental nuclei from in vivo 7 T MRI. *NeuroImage*, 170, 222-230. https://doi.org/10.1016/j.neuroimage.2017.04.070

Bianciardi, M., Toschi, N., Edlow, B. L., Eichner, C., Setsompop, K., Polimeni, J. R., Brown, E. N., Kinney, H. C., Rosen, B. R., & Wald, L. L. (2015). Toward an in vivo neuroimaging template of human brainstem nuclei of the ascending arousal, autonomic, and motor systems. *Brain Connectivity*, 5(10), 597-607. https://doi.org/10.1089/brain.2015.0347

Cassidy, C. M., Zucca, F. A., Girgis, R. R., Baker, S. C., Weinstein, J. J., Sharp, M. E., Bellei, C., Valmadre, A., Vanegas, N., Kegeles, L. S., Brucato, G., Kang, U. J., Sulzer, D., Zecca, L., Abi-Dargham, A., & Horga, G. (2019). Neuromelanin-sensitive MRI as a noninvasive proxy measure of dopamine function in the human brain. *PNAS*, 116(11), 5108-5117. https://doi.org/10.1073/pnas.1807983116

Ciric, R., Thompson, W. H., Lorenz, R., Goncalves, M., MacNicol, E. E., Markiewicz, C. J., Halchenko, Y. O., Ghosh, S. S., Gorgolewski, K. J., Poldrack, R. A., & Esteban, O. (2022). TemplateFlow: FAIR-sharing of multi-scale, multi-species brain models. *Nature Methods*, 19(12), 1568-1571. https://doi.org/10.1038/s41592-022-01681-2

Coulombe, V., Saikali, S., Goetz, L., Takech, M. A., Philippe, É., Parent, A., & Parent, M. (2021). A topographic atlas of the human brainstem in the ponto-mesencephalic junction plane. *Frontiers in Neuroanatomy*, 15, 627656. https://doi.org/10.3389/fnana.2021.627656

Desikan, R. S., Ségonne, F., Fischl, B., Quinn, B. T., Dickerson, B. C., Blacker, D., Buckner, R. L., Dale, A. M., Maguire, R. P., Hyman, B. T., Albert, M. S., & Killiany, R. J. (2006). An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 31(3), 968-980. https://doi.org/10.1016/j.neuroimage.2006.01.021

Fonov, V., Evans, A. C., Botteron, K., Almli, C. R., McKinstry, R. C., & Collins, D. L. (2011). Unbiased average age-appropriate atlases for pediatric studies. *NeuroImage*, 54(1), 313-327. https://doi.org/10.1016/j.neuroimage.2010.07.033

Fonov, V. S., Evans, A. C., McKinstry, R. C., Almli, C. R., & Collins, D. L. (2009). Unbiased nonlinear average age-appropriate brain templates from birth to adulthood. *NeuroImage*, 47, S102. https://doi.org/10.1016/S1053-8119(09)70884-5

Frazier, J. A., Chiu, S., Breeze, J. L., Makris, N., Lange, N., Kennedy, D. N., Herbert, M. R., Bent, E. K., Koneru, V. K., Dieterich, M. E., Hodge, S. M., Rauch, S. L., Grant, P. E., Cohen, B. M., Seidman, L. J., Caviness, V. S., & Biederman, J. (2005). Structural brain magnetic resonance imaging of limbic and thalamic volumes in pediatric bipolar disorder. *American Journal of Psychiatry*, 162(7), 1256-1265. https://doi.org/10.1176/appi.ajp.162.7.1256

García-Gomar, M. G., Strong, C., Toschi, N., Singh, K., Rosen, B. R., Wald, L. L., & Bianciardi, M. (2019). In vivo probabilistic structural atlas of the inferior and superior colliculi, medial and lateral geniculate nuclei and superior olivary complex in humans based on 7 Tesla MRI. *Frontiers in Neuroscience*, 13, 764. https://doi.org/10.3389/fnins.2019.00764

Goldstein, J. M., Seidman, L. J., Makris, N., Ahern, T., O'Brien, L. M., Caviness, V. S., Kennedy, D. N., Faraone, S. V., & Tsuang, M. T. (2007). Hypothalamic abnormalities in schizophrenia: Sex effects and genetic vulnerability. *Biological Psychiatry*, 61(8), 935-945. https://doi.org/10.1016/j.biopsych.2006.06.027

Makris, N., Goldstein, J. M., Kennedy, D., Hodge, S. M., Caviness, V. S., Faraone, S. V., Tsuang, M. T., & Seidman, L. J. (2006). Decreased volume of left and total anterior insular lobule in schizophrenia. *Schizophrenia Research*, 83(2-3), 155-171. https://doi.org/10.1016/j.schres.2005.11.020

Nakamura, Y., Okada, N., Kunimatsu, A., Kasai, K., & Koike, S. (2018). Anatomical templates of the midbrain ventral tegmental area and substantia nigra for Asian populations. *Frontiers in Psychiatry*, 9, 383. https://doi.org/10.3389/fpsyt.2018.00383

Pauli, W. M., Nili, A. N., & Tyszka, J. M. (2018). A high-resolution probabilistic in vivo atlas of human subcortical brain nuclei. *Scientific Data*, 5, 180063. https://doi.org/10.1038/sdata.2018.63

Safai, A., Prasad, S., Chougule, T., Saini, J., Pal, P. K., & Ingalhalikar, M. (2020). Microstructural abnormalities of substantia nigra in Parkinson's disease: A neuromelanin sensitive MRI atlas based study. *Human Brain Mapping*, 41(5), 1323-1333. https://doi.org/10.1002/hbm.24878

Singh, K., García-Gomar, M. G., & Bianciardi, M. (2021). Probabilistic atlas of the mesencephalic reticular formation, isthmic reticular formation, microcellular tegmental nucleus, ventral tegmental area nucleus complex, and caudal-rostral linear raphe nucleus complex in living humans from 7 Tesla magnetic resonance imaging. *Brain Connectivity*, 11(8), 613-623. https://doi.org/10.1089/brain.2020.0975

Smith, S. M., et al. (2004). Advances in functional and structural MR image analysis and implementation as FSL. *NeuroImage*, 23, S208-S219. https://doi.org/10.1016/j.neuroimage.2004.07.051

Wengler, K., He, X., Abi-Dargham, A., & Horga, G. (2020). Reproducibility assessment of neuromelanin-sensitive magnetic resonance imaging protocols for region-of-interest and voxelwise analyses. *NeuroImage*, 208, 116457. https://doi.org/10.1016/j.neuroimage.2019.116457

---

## License

The code is under the MIT licence; see [LICENSE](LICENSE). The atlases in `resources/` keep
their own licences: CC BY 4.0 for CIT168, the GNU AGPL v3 for the NMS-SNc atlas, CC BY-SA 4.0
for the Harvard-Oxford brainstem mask, and a copyright notice that must stay with the MNI
template. The midbrain prior is not included, because the BrainstemNavigator licence does not
allow sharing files derived from it. See [resources/README.md](resources/README.md).
