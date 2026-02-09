# Rigaku-tools
A python code to extract UB matrix from indexed Bragg reflections in the Rigaku Smartlab High-resolution diffractometer. This can be used to compute thin-film substrate crystal axis alignments and strain with respect to a known crystal structure. The Rigaku Smartlab uses $\theta \omega \phi \chi$. This code uses the Busing-Levy conventions.

Given 2 (hkl) Brag reflections and their positions measured by the goniometers and the crystal lattice parameters $a, b, c, \alpha, \beta, \gamma$ this code can estimate the UB matrix. Using this we can find the goniometer positions of any reflection.

Given 3 (hkl) Bragg reflections, it is possible to fit for the lattice parameters of a crystal and the alignment of the crystal axes in the lab frame.
