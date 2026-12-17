# Les Fortiches · NanoMEGAS Challenge 1.1

## Experimental structure validation · December 17, 2026

SHELXT 2018/2 recovered the aspirin structure from the [merged intensities](../examples/aspirin.hkl) of 316 patterns selected from 664 experimental images. Its first solution (`input_a.res`, P2₁/c) contained **13/13 non-hydrogen sites per molecule**. Across the four molecules in the unit cell, the root-mean-square displacement from ACSALA33 was **0.116 Å**. We [matched sites by position](../src/benchmark/structure.py) without atom labels, then checked the elements. Element assignments agreed at **52/52 sites**. This comparison excludes hydrogen atoms and does not establish that every pattern was indexed correctly.

The [cone pipeline](../src/pipelines/cone.toml) used the unit-cell metric for indexing. Shared intensities and the intensity difference between odd and even *h* in the *h0l* plane guided the choice of *a* and *c*. We made these decisions without the reference coordinates, the reference space group or a SHELX solution. SHELXT subsequently changed the basis for the entire merged dataset (a′ = c, b′ = −b, c′ = a).

### Reproduce the comparison

Follow the [local setup instructions](../README.md#run-the-app-locally) with `shelxt` on your `PATH`. Choose **Load PED archive (.zip)**, select the raw data and click **Run indexing pipeline**. The resulting `monoclinic.hkl` matched the linked HKL file byte for byte.

In **Structure**, choose **Solve structure**. The [local solver](../src/web/solver.py) runs `shelxt input -l2 -t4 -a0.8` on all 1,497 reflections with the [cell and composition instructions](../src/benchmark/hkl_check.py). We evaluated only the first of four solutions, without SHELXL refinement. Download `input.log`, `input_a.res`, `candidate.cif` and `comparison.json` to inspect the result.
