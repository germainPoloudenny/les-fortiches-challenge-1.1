# Reproducing earlier experiments

The sections below walk through the experiments in sequence. Some require local files under `results/` that Git excludes. If you have a fresh clone, start with the [README](../README.md). Run commands from the repository root and archive any outputs you need before repeating an experiment.

```bash
python3 -m src.diffraction.indexing.peaks data/raw.zip
python3 -m src.diffraction.indexing.indexing
python3 -m src.diffraction.structure.reflections
shelxt monoclinic -l2 -t8
```

SHELXT is an external program. The scripts write results to the repository root and overwrite files with the same names. Run the independent simulation with `python3 -m src.diffraction.validation.simulation`. It uses the detector calibration of 0.00583 Å⁻¹/pixel and the precession semi-angle of 1° supplied by NanoMEGAS. The accelerating voltage of 200 kV is an assumption.

To run the experiments in sequence from a fresh clone, archive the first run’s outputs where the subsequent scripts expect to find them. The copy command runs only if directory creation succeeds.

```bash
mkdir -p results
mkdir results/initial && cp frames.csv peaks.csv candidates.csv monoclinic.ins monoclinic.hkl results/initial/
```

## First run

The local results are archived in `results/initial/`. Of the 664 images, 410 yielded a candidate indexing solution. The first merging run retained 227 of these images. SHELXT did not solve the structure. The indexing still needs validation.

## Distinguishing the a and c axes

To choose between the indexing solutions `(h, k, l)` and `(l, -k, h)`, the script compares the intensities of reflections shared by multiple images. By default, it reads `results/initial/candidates.csv`. From the repository root, specify an output directory that does not yet exist.

```bash
python3 -m src.diffraction.axes.disambiguation --output results/ambiguity
(cd results/ambiguity && shelxt monoclinic -l2 -t8)
```

The directory contains both candidate solutions (`alternatives.csv`), the choice for each image (`choices.csv`), the merged intensities (`monoclinic.hkl`) and a summary (`summary.json`). The built-in simulation tests the method using known orientations and synthetic intensities. On experimental images, the check measures intensity consistency across reflection families excluded from the axis selection step. Validating the full procedure requires solving the structure.

## Evaluating images with 8 to 11 indexed spots

To measure how much these images contribute, the script optimizes the axis choices separately for each threshold from 8 to 12 indexed spots per image. It runs SHELXT on each merged dataset. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.validation.thresholds --output results/thresholds
```

A sixth merge keeps the axis choices made at the 12-spot threshold and adds images with 8 to 11 spots that meet three heuristic criteria.

- The axis choice made at the 8-spot threshold holds in at least four of five trials that omit reflection families.
- The image shares at least four distinct reflections with the dataset merged at the 12-spot threshold.
- For those shared reflections, the Spearman rank correlation between the image intensities and the merged intensities is at least 0.6.

See `8/choices.csv` for the choice made for each image and `summary.csv` to compare the six merges. Coverage is the fraction of reflections predicted by the unit cell geometry that were observed. The denominator includes systematic absences.

## Reindexing images from multiple starting orientations

To reduce the risk of discarding a plausible orientation during the initial screening, the new indexing algorithm refines up to eight starting orientations per image. It jointly fits the rotation, center and projection scale (±1%). Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.indexing.reindexing --output results/reindexing
```

The test compares the two indexing algorithms on two independent sets of simulated peaks. Each set contains 100 low-noise images, 100 noisy images with 24 spurious peaks each and 100 control images made up of peak pairs with no shared lattice. For an image with a lattice, the algorithm must assign at least eight index triplets correctly, and at least 80% of all assigned triplets must be correct. A single transformation applies to the whole image and may swap the a and c axes. Any indexing solution for a control image counts as a false positive. The second set tests the threshold of 12 indexed spots.

For experimental data, the script checks the image list in `data/raw.zip` and reuses the peaks and centers from `results/initial/`. The `thresholds/` subdirectory contains the six merged datasets and the results of the SHELXT structure solution attempts.

## Comparing detector calibrations

To test whether calibration varies with direction, the script compares the nominal value (`fixed`), a single scale for all images (`global`) and an elliptical correction (`ellipse`). It uses `results/initial/` and `results/reindexing/`. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.indexing.calibration --output results/calibration
```

The simulated peak test compares a known distortion with an undistorted control. For experimental data, the script sets aside a quarter of the images for testing before fitting any parameters. It fits the distances of the spots from the center on the remaining three quarters, giving less weight to large deviations. The estimate still depends on the candidate orientations from the previous reindexing step because it uses only images with at least 12 indexed spots in that step.

For each model, the script applies a symmetric matrix to the vectors measured from the center, then reindexes the images with the scale fixed. It runs SHELXT on each dataset merged at the 12-spot threshold. See `summary.csv` to compare the three runs.

## Measuring intensity reproducibility with CC½

CC½ is the Pearson correlation between the mean intensities of reflections common to two halves of the data. The script uses `results/initial/`, `results/thresholds/` and `results/reindexing/`. From the repository root, specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.validation.cc_half --output results/cc_half
```

The script makes 100 balanced splits into two groups, keeping each image intact. For each split, it repeats axis selection independently in each half (`independent`), then measures CC½ overall and by resolution range. Two controls assess the effects of using median intensities for merging and of reusing the archived axis choices (`archive`). Those choices draw on all images, so the two halves are statistically dependent.

See `splits.csv` for individual splits and `summary.csv` for the summary. The 5th and 95th percentiles describe variation across splits. They do not define a confidence interval.

## Integrating intensities at predicted positions

To look for weak signals in the 317 images with at least 12 indexed spots, the script rereads `data/raw.zip` and uses `results/initial/` and `results/reindexing/`. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.intensities.integration --output results/integration_v2
```

The script predicts positions from the orientation at rank 1 using a precession semi-angle of 1° and an assumed accelerating voltage of 200 kV. Swapping the a and c axes changes the indices assigned to those positions. The script retains negative intensities after background subtraction. A measurement at a predicted position alone does not establish that a peak is present.

- `prediction` uses only predicted positions.
- `addition` keeps indexed peaks and adds measurements at predicted positions more than 7 pixels from any detected peak. It counts each index triplet at most once per image.

For each of the 100 splits, the script estimates the axes again independently in each half. The file `summary.csv` summarizes CC½ for three reflection selections.

- `all` keeps the reflections common to both halves for each method.
- `intersection` requires each reflection to appear in both halves for all three methods, including the baseline that uses indexed peaks alone.
- `no_indexed_peak` evaluates each variant on indices present in both of its halves and absent from both halves of the baseline.

For all three SHELXT exports, the script calculates the mean intensity of each reflection within each image, then averages across images. It estimates uncertainty from the spread across images. When only one image contributes, the script uses the median spread in the same resolution range. The file `coverage.csv` reports the fraction of reflections with an available measurement.

## Comparing merging methods

To account for local noise, the script uses measurements from the `prediction` variant for all 317 images. It reads `results/integration_v2/measurements.csv` and `results/reindexing/`. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.intensities.merging --output results/merging
```

Both the CC½ calculation and the SHELXT exports use a single intensity per image and index triplet, the mean of the corresponding measurements. The control keeps the original scales. For the other four runs, the script adjusts image scales using differences in the logarithms of the intensities of shared reflections.

- Arithmetic mean.
- Median.
- Inverse-variance weighted mean accounting for variation across images.
- Adaptation of [SerialMerge (Smeets and Wan, 2017)](https://www.stefsmeets.nl/articles/serialmerge/2017_smeets_serial-electron-crystallography-merging-diffraction-data-through-rank-aggregation.pdf). The script uses a spectral method to rank reflections, then assigns the sorted mean intensities to reflections in that order.

For each of the 100 splits, the script estimates the axes and adjusts the scales independently in each half. `summary.csv` reports CC½ for reflections common to both halves and for the subset also present among the original indexed peaks in both halves. `shelxt.csv` lists the structure solution attempts using all reflections and then using resolution limits of 1 Å and 1.2 Å. The exported uncertainties remain approximate.

## Testing hybrid merging

To assess the contribution of SerialMerge at high resolution, the script retains the weighted mean when the spacing d between lattice planes is at least 1.2 Å. Use the same prerequisites as for the previous comparison. Run the command from the repository root and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.intensities.merging --hybrid --output results/hybrid
```

Below 1.2 Å, the `direct` variant uses SerialMerge intensities. The `ranks` variant sorts the weighted intensities, keeping each value paired with its uncertainty, then reassigns them to reflections according to the SerialMerge ranking. It processes the ranges 1 Å < d < 1.2 Å and d ≤ 1 Å separately.

The CC½ calculation uses 100 new splits of the same images, numbered 100 to 199. For each variant, SHELXT processes all reflections and then those with d ≥ 1 Å. At a resolution limit of 1.2 Å, both variants yield the same data as the weighted mean tested earlier.

## Comparing orientations under precession

To measure how precession affects orientation selection, the script repeats the refinement of each archived orientation for the 317 images. It uses the distance to the precession cone with a semi-angle of 1° and assumes an accelerating voltage of 200 kV. It reads `data/raw.zip`, `results/initial/`, `results/reindexing/` and `results/integration_v2/`. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.indexing.precession --output results/precession
```

The simulation uses peaks with known indices and synthetic intensities. For experimental data, the script compares the original planar refinement with two variants that use the cone. The comparison includes only images with at least 12 indexed spots under each of the three methods. The first variant selects the orientation with the best geometric score. The second adds 0.5 times the score for intensity agreement with other images to the geometric score. To make this agreement independent of the choice between the a and c axes, the script groups reflections that exchange places when these axes are swapped.

For the 100 splits numbered 100 to 199, the script repeats the choices independently in each half and measures CC½ after direct hybrid merging. The axis stability check holds the selected orientation fixed and aligns the overall sign of the axis choices before comparing them. SHELXT attempts to solve the structure from the merged data.

## Checking orientations against held-out peaks

To test whether an orientation predicts peaks excluded from the fit, the script examines the 316 images selected using the cone geometry and runs a control on 300 simulated images. It uses `data/raw.zip`, `results/initial/`, `results/precession/` and `results/reindexing/`. Run the command from the repository root with `shelxt` on your `PATH` and specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.validation.holdout --output results/validation
```

The script uses the archived center only to group opposite peaks less than 4 pixels from their expected symmetric positions. In each of five draws per image, it sets aside about 30% of the peaks, keeping groups intact. Starting from the direct beam, it fits the center and orientation using the remaining peaks. Each held-out group carries equal weight. Among other criteria, a correct peak prediction requires a positional error below 1.6 pixels and a distance from the cone below 1.3 pixels.

The score for each image (`scores.csv`) is the mean difference between the prediction rate and the rate obtained with 128 random rotations around the beam. A failed fit contributes zero to the score. A second control uses 128 random orientations in three dimensions. The score measures reproducibility within each image. It does not give the probability that the final orientation is correct.

The script selects the top 100, 150, 240 and 316 images in the ranking. It compares CC½ after direct hybrid merging over 100 nested splits (`summary.csv`) and records the SHELXT structure solution attempts in `shelxt.csv`.

## Testing the pipeline on a synthetic crystal

To identify where reconstruction quality deteriorates, the script first tests SHELXT on ideal intensities and then on data from simulated images. Run the command from the repository root with `gemmi==0.7.3` installed and `shelxt` on your `PATH`. Specify an output directory that does not yet exist.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m src.diffraction.validation.positive_control --output results/positive
```

The synthetic crystal uses the challenge unit cell parameters without a molecular model. Its eight independent sites (five carbon and three oxygen) give 32 positions per unit cell in space group P2/m. The simulator calculates intensities in the kinematic approximation using Gemmi’s C4322 electron scattering factors.

All four series of TIFF images generated in memory use the same 664 orientations. Starting with noise-free images, the simulator successively adds Poisson noise, introduces an elliptical distortion of ±0.5% and randomly removes 35% of the visible reflections.

The indexing algorithm has no access to the exact positions or scales. Only the simulator, the evaluation procedure and the control that integrates intensities at known positions (`oracle`) have access to them. After an origin shift, each reconstructed position must match a distinct simulated position within 0.30 Å, and vice versa. The evaluation assesses carbon and oxygen identification separately.
