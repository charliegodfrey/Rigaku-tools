# Rigaku-tools
A python code to extract UB matrix from indexed Bragg reflections in the Rigaku Smartlab High-resolution diffractometer. This can be used to compute thin-film substrate crystal axis alignments and strain with respect to a known crystal structure. The Rigaku Smartlab uses $\theta \omega \phi \chi$. This code uses the Busing-Levy conventions.

Given 2 (hkl) Brag reflections and their positions measured by the goniometers and the crystal lattice parameters $a, b, c, \alpha, \beta, \gamma$ this code can estimate the UB matrix. Using this we can find the goniometer positions of any reflection.

Given 3 (hkl) Bragg reflections, it is possible to fit for the lattice parameters of a crystal and the alignment of the crystal axes in the lab frame.


## Files
- `Rigaku_tools.py`: main Python script containing all the helper functions.
- `Rigaku-tools-example-notebook.ipynb`: Minimal use case with example data from a Rigaku experiment.

### `Rigaku_tools.py`
A utility module providing functions for crystallographic calculations, including:

- Conversion of SmartLab angles to the Busing–Levy convention
- Construction of **B**, **U**, and **UB** matrices
- Least-squares refinement of the UB matrix
- Extraction of lattice parameters from a UB matrix
- Generation of lattice vector matrices
- Calculation of strain tensors
- Monte Carlo propagation of angular uncertainties to estimate errors in:
  - UB matrices
  - Lattice parameters
  - Lattice vector matrices
  - Strain tensors

This file is intended to be **imported**, not run directly.

---

### `Rigaku-tools-example-notebook.ipynb`
An example Jupyter notebook demonstrating how to use the functions in `Rigaku_tools.py`. The notebook walks through:

- Defining crystal and reflection metadata
- Performing UB matrix refinement
- Running Monte Carlo simulations to propagate measurement uncertainties
- Extracting and reporting lattice parameters
- Displaying matrices and parameters in a clear `value ± uncertainty` format

---

## Typical Workflow

1. **Prepare reflection data**  
   Each diffraction reflection is defined as a dictionary containing:
   - Miller indices (`hkl`)
   - Measured SmartLab angles in degrees
   - Associated angular uncertainties

2. **Define crystal metadata**  
   Combine the reflection list with the X-ray source wavelength and sample name into a single `crystal_info_dict`.

3. **UB matrix refinement**
   - Use `least_squares_minimisation_UB_matrix` to compute an initial UB matrix.
   - Use `monte_carlo_experiment` to propagate experimental uncertainties and estimate standard deviations.

4. **Post-processing**
   - Extract lattice parameters from the refined UB matrix
   - Generate lattice vector matrices
   - Calculate strain tensors when comparing strained and unstrained states

5. **Reporting**
   - Results are printed with correctly rounded uncertainties
   - Output is suitable for inclusion in lab notebooks or publications

---
