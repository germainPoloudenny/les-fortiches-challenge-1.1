# Les Fortiches · Challenge 1.1 · Aspirin diffraction

Aspirin’s *a* and *c* axes differ in length by just 0.3%, so two ways of indexing the same diffraction pattern predict nearly identical spot positions. For [Challenge 1.1](https://miro.com/app/board/uXjVH5mMH78=/?moveToWidget=3458764693306842998), we built an interactive app to compare the two assignments and inspect the weak reflections that help distinguish them.

[Set up the app](#run-the-app-locally) and run `python run.py`. The **Reference dataset** opens in your browser with precomputed results. You can explore all three views without downloading the raw images or installing SHELX.

1. In **Patterns**, switch between A and B on an indexed pattern and compare the predicted spots.
2. In **Reciprocal space**, highlight odd *h* in the *h0l* plane. The video shows how this symmetry test tips the choice from A to B for one pattern. The test changed 19 of 316 assignments in the video run and 20 of 316 in the standard run shown in the app.
3. In **Structure**, compare the 13 non-hydrogen sites with ACSALA33. The app shows the standard run **before refinement** (RMSD 0.116 Å). The video reports 0.113 Å **after SHELXL refinement** of the video run.

## Reflection list for evaluation

Use [aspirin.hkl](examples/aspirin.hkl) for evaluation. This is the file exported by the app. The [video run](examples/video.hkl) used the same `cone` pipeline in a different software environment. Both runs retained the same 316 of 664 patterns, yielded 1,497 unique reflections and recovered all nine carbon and four oxygen sites.

| Run | Integrated measurements | CC½ | RMSD from ACSALA33 after SHELXL |
| --- | ---: | ---: | ---: |
| Standard, Python 3.12 | 52,258 | 0.793 | [0.115 Å](validation/aspirin.cif) |
| Video, Python 3.13 | 52,412 | 0.800 | [0.113 Å](validation/video.cif) |

The separate command-line validation uses the known connectivity of aspirin for element assignment before SHELXL refinement. Neither indexing nor merging uses reference coordinates or the reference space group.

The [run records](validation/runs.json) include dependency versions, solver settings and file hashes. The [subset results](validation/subsets.csv) compare the standard axis assignment with and without the symmetry term before refinement.

## Run the app locally

Open a terminal in the folder containing `run.py` and use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

In Windows PowerShell, replace the first two commands with `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

The app opens in your default browser. To open it manually, run `python run.py --web --no-browser` and follow the local address printed in the terminal. Press Ctrl+C in the terminal to stop the app.

## Inspect or reproduce the results

Choose **Reference dataset** to inspect the precomputed results for 664 aspirin patterns and their [merged intensities](examples/aspirin.hkl). To repeat the analysis locally, choose **Load PED archive (.zip)**, select the NanoMEGAS archive and click **Run indexing pipeline**. The app runs the same `cone` pipeline as the command line.

- **Patterns** overlays observed spots and predicted reflections. Switching between axis assignments A and B changes only the display. **Export merged HKL** saves the pipeline's intensities and standard uncertainties.
- **Reciprocal space** compares merged I/σ(I) on the h0l plane after geometric indexing, intensity consensus and the parity check. Highlight odd h to inspect weak reflections.
- **Structure** superposes the SHELXT solution and ACSALA33. Select an atom to inspect its displacement. The reference dataset includes a precomputed comparison.

To solve the experimental HKL locally, put `shelxt` on your `PATH` (tested with SHELXT 2018/2) and choose **Solve structure**. The app runs `shelxt input -l2 -t4 -a0.8` without SHELXL refinement. Only after solving does it match non-H atoms in `input_a.res` by position against the embedded ACSALA33 coordinates. Loading a CIF does not affect this check. You can download the solver inputs and results.

**Simulated demo** indexes 24 simulated patterns without the challenge data or SHELX. Structure solving is unavailable for the demo.

To run the demo and tests from the command line, use the Python environment above. Tests that require missing local archives are skipped.

```sh
python run.py --demo
python -m unittest
```

## Code layout

- Configure a variant in `src/pipelines/` and follow its stages in [src/diffraction/pipeline.py](src/diffraction/pipeline.py).
- Edit the relevant stage under `src/diffraction/` in `indexing/`, `axes/`, `intensities/`, `structure/` or `validation/`.
- Add tests in `tests/` and compare results with the scripts in `src/benchmark/`.

## Compare methods on the 664 aspirin images

Download the `AspirinData/raw` folder as a ZIP file from [NanoMEGAS](https://1drv.ms/f/c/ba639cd8e887b925/IgCcDTa2Y0RDRpmfPffYI9_JAXcnDdrRjUmpL0NwVzAiv0E?e=ihzXDK). Save it as `data/raw.zip`, keeping the TIFF files inside the `raw/` folder.

With the 664 experimental images in `data/raw.zip`, run the [cone pipeline](src/pipelines/cone.toml) to export [indexed intensities](examples/aspirin.hkl) to `results/runs/cone/<id>/monoclinic.hkl`. This step requires neither SHELX nor a reference structure.

```sh
python run.py --pipeline cone --workers 8
```

For the separate command-line validation with SHELXL refinement, put `shelxt` and `shelxl` on your `PATH` and save the organizers’ ACSALA33 CIF as `data/ACSALA33.cif`. The following command repeats the pipeline, solves and refines the structure, then compares the selected candidate with the reference.

```sh
python run.py --pipeline cone --workers 8 --solve --reference data/ACSALA33.cif
```

### Earlier methods

The [team’s baseline](src/pipelines/baseline.toml) uses a candidate structure derived from the measurements to reconsider the axis choices. It requires the external executables `shelxt` and `shelxl` on your `PATH`. The [variant](src/pipelines/variant.toml) stops after merging, before this correction, so you can generate an initial intensity file without SHELX.

```bash
python run.py --pipeline variant
python run.py --pipeline baseline --workers 8
python run.py --compare baseline variant
```

Each run writes intensities to `results/runs/<pipeline>/<id>/monoclinic.hkl`. The table in `results/leaderboard.md` compares the latest successful runs. When measuring the correlation between intensities from two halves of the dataset, the benchmark keeps the axis choices made using all images. The comparison is descriptive.

### Compare a candidate structure with a published CIF

The optional `--solve` step requires SHELXT and SHELXL. It writes the selected candidate to `candidate.cif` without hydrogen atoms. For comparison, save the CIF from [COD 7247819](https://www.crystallography.net/cod/7247819.html) as `data/7247819.cif`. Its unit cell matches the challenge parameters. The official reference is ACSALA33.

```bash
python run.py --pipeline variant --workers 8 --solve --reference data/7247819.cif
python run.py --compare variant
```

For the baseline, replace `variant` with `baseline` in both commands. The evaluator uses `--reference` only after candidate selection. Indexing and fitting never use the reference. The evaluator matches atomic positions without using atom labels and reports the root-mean-square deviation (RMSD) in Å and element agreement for the matched pairs.

## Further reading

- [Reproduce the aspirin structure validation](docs/challenge-1-1.md)
- [Reproduce earlier experiments](docs/experiments.md)
