# Rigaku-tools
An object-oriented python code to extract UB matrix from indexed Bragg reflections in the Rigaku Smartlab High-resolution diffractometer. This can be used to compute thin-film substrate crystal axis alignments and strain with respect to a known crystal structure. The Rigaku Smartlab uses $\theta \omega \phi \chi$. This code uses the Busing-Levy conventions.

Given 2 (hkl) Brag reflections and their positions measured by the goniometers and the crystal lattice parameters $a, b, c, \alpha, \beta, \gamma$ this code can estimate the UB matrix. Using this we can find the goniometer positions of any reflection.

Given >2 (hkl) Bragg reflections, it is possible to fit for the lattice parameters of a crystal and the alignment of the crystal axes in the lab frame.


## Files
- `Rigaku_tools.py`: main Python script containing the `Crystal` class.
- `Rigaku-tools-example-notebook.ipynb`: Minimal use case with example data from a Rigaku experiment.

### `Rigaku_tools.py`
A utility module providing functions for crystallographic calculations kept within the `Crystal` Class.

This file is intended to be **imported**, not run directly.

---

### `Rigaku-tools-example-notebook.ipynb`
An example Jupyter notebook demonstrating how to use the functions in `Rigaku_tools.py`. The notebook walks through:

- Defining an instance of the Crystal class with expected lattice parameters, reflection (hkl) index and associated goniometer positions (and uncertainties in goniometer positions).
- Performing UB matrix refinement from the measured reflections.
- Running Monte Carlo simulations to propagate measurement uncertainties
- Extracting and reporting lattice parameters.
---

## Typical Workflow

1. **Prepare reflection data**  
   Each diffraction reflection is defined as a dictionary containing:
   - Miller indices (`hkl`)
   - Measured SmartLab goniometer angles in degrees
   - Associated angular uncertainties
2. **Define crystal metadata**  
   Combine the reflection list with the X-ray source wavelength and sample name into a single instantiation of a Crystal Class.
3. **Compute an initial UB-matrix**
   - Using 2 reflections and known lattice parameters 'calculate_UB_from_two_reflections'. This can be used to compute the location of all Bragg peaks (Not implemented).
4. **UB matrix refinement**
   - Use `monte_carlo_experiment` to compute a UB matrix and estimate standard deviations. This also computes the lattice parameters and standard errors and stores and prints these.
5. **Calculate strain with respect to a reference state**
   - Calculate strain tensors when comparing strained and unstrained states.
---
