# Rigaku-tools
A python code to extract UB matrix from indexed Bragg reflections in the Rigaku Smartlab High-resolution diffractometer. This can be used to compute thin-film substrate crystal axis alignments and strain from a known crystal structure.

Given 3 (hkl) Bragg reflections and their positions measured by the goniometers, it is possible to find the lattice parameters of a crystal and the alignment of the crystal axes in the lab frame. The Rigaku Smartlab uses $\theta \omega \chi \phi$. This code uses the Busing-Levy conventions.
