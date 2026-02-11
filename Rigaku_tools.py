# rigaku_crystal.py
# Object-oriented refactor of Rigaku_tools.py functionality
# (refactor based on the uploaded module). :contentReference[oaicite:1]{index=1}

import numpy as np
import math
import pickle
from datetime import datetime
import scipy.linalg


# -----------------------
# Utility functions
# -----------------------
def create_filename_timestamp(prefix="data", ext="pkl"):
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}.{ext}"


def calculate_lattice_param_std_dev(list_of_param_dicts):
    if not list_of_param_dicts:
        return None

    param_keys = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    param_values = {k: [] for k in param_keys}

    for i, param_dict in enumerate(list_of_param_dicts):
        if not isinstance(param_dict, dict):
            continue
        for key in param_keys:
            if key not in param_dict or not isinstance(param_dict[key], (int, float, np.floating, np.integer)):
                return None
            param_values[key].append(param_dict[key])

    std_devs = {}
    for key in param_keys:
        if len(param_values[key]) == 0:
            std_devs[key] = np.nan
        else:
            std_devs[key] = np.std(param_values[key], ddof=1) if len(param_values[key]) > 1 else 0.0
    return std_devs


def _format_value_uncertainty_pair(value, uncertainty_val, default_dp_for_zero_unc=3):
    if not (np.isfinite(value) and np.isfinite(uncertainty_val)):
        return f"{value} ± {uncertainty_val}"

    if uncertainty_val < 0:
        val_str_err = f"{value:.{default_dp_for_zero_unc}f}"
        return f"{val_str_err} ± {uncertainty_val} (Error: Negative Uncertainty)"

    if np.isclose(uncertainty_val, 0.0):
        val_str = f"{value:.{default_dp_for_zero_unc}f}"
        unc_str = f"{0.0:.{default_dp_for_zero_unc}f}"
        return f"{val_str} ± {unc_str}"

    exponent_orig = math.floor(math.log10(uncertainty_val))
    scaled_uncertainty = uncertainty_val / (10**exponent_orig)
    rounded_scaled_uncertainty = np.round(scaled_uncertainty)

    exponent_final = exponent_orig
    if np.isclose(rounded_scaled_uncertainty, 10.0) and scaled_uncertainty < 9.9999999995:
        rounded_scaled_uncertainty = 1.0
        exponent_final += 1

    rounded_uncertainty = rounded_scaled_uncertainty * (10**exponent_final)
    dp_for_rounding_value = -int(exponent_final)
    dp_for_string_format = max(0, dp_for_rounding_value)
    value_rounded = np.round(value, dp_for_rounding_value)

    val_str = f"{value_rounded:.{dp_for_string_format}f}"
    unc_str = f"{rounded_uncertainty:.{dp_for_string_format}f}"
    return f"{val_str} ± {unc_str}"


def print_matrix_with_uncertainties(values_matrix, uncertainties_matrix, default_dp_for_zero_unc=1):
    if not isinstance(values_matrix, np.ndarray) or not isinstance(uncertainties_matrix, np.ndarray):
        raise TypeError("Input matrices must be NumPy arrays.")
    if values_matrix.shape != uncertainties_matrix.shape:
        raise ValueError("Values matrix and uncertainties matrix must have the same shape.")
    if values_matrix.ndim != 2:
        raise ValueError("Input matrices must be 2-dimensional.")

    print("[")
    for i in range(values_matrix.shape[0]):
        row_str = "  ["
        for j in range(values_matrix.shape[1]):
            value = values_matrix[i, j]
            uncertainty = uncertainties_matrix[i, j]
            element_str = _format_value_uncertainty_pair(value, uncertainty, default_dp_for_zero_unc)
            row_str += element_str
            if j < values_matrix.shape[1] - 1:
                row_str += ", "
        row_str += "]"
        if i < values_matrix.shape[0] - 1:
            row_str += ","
        print(row_str)
    print("]")

# -----------------------
# Physics / crystallography helpers
# -----------------------
def calculate_G_tensor(lattice_params):
    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']
    G_tensor = np.array([[a**2, a*b*np.cos(gamma), a*c*np.cos(beta)],
                         [a*b*np.cos(gamma), b**2, b*c*np.cos(alpha)],
                         [a*c*np.cos(beta), b*c*np.cos(alpha), c**2]])
    return G_tensor


def calculate_G_star_tensor(lattice_params):
    G_star_tensor = calculate_G_tensor(lattice_params)
    return ((2*np.pi)**2) * np.linalg.inv(G_star_tensor)


def calculate_B(lattice_params):
    # Reverted to original definition: keep math exactly as in original module
    G_star_tensor = calculate_G_star_tensor(lattice_params)

    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']

    a_star = np.sqrt(G_star_tensor[0,0])
    b_star = np.sqrt(G_star_tensor[1,1])
    c_star = np.sqrt(G_star_tensor[2,2])
    alpha_star = np.arccos(G_star_tensor[1,2]/(b_star*c_star))
    beta_star = np.arccos(G_star_tensor[0,2]/(a_star*c_star))
    gamma_star = np.arccos(G_star_tensor[0,1]/(a_star*b_star))

    rec_params = {
        'a_star': a_star, 'b_star': b_star, 'c_star': c_star,
        'alpha_star':alpha_star, 'beta_star':beta_star, 'gamma_star':gamma_star}
    B = np.array([[a_star,b_star*np.cos(gamma_star),c_star*np.cos(beta_star)],
                 [0,b_star*np.sin(gamma_star),-c_star*np.sin(beta_star)*np.cos(alpha)],
                 [0, 0, 2*np.pi/c]])  # <<-- original expression preserved
    return B, rec_params


def generate_lattice_vector_matrix(lattice_params):
    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']

    cx = c*np.cos(beta)
    cy = c*(np.cos(alpha)-np.cos(beta)*np.cos(gamma))/np.sin(gamma)
    cz = np.sqrt(c**2 - cx**2 - cy**2)
    M = np.array([[a, b*np.cos(gamma), cx],
                  [0, b*np.sin(gamma), cy],
                  [0, 0, cz]])
    return M


def generate_strain_tensor(M_0, M_1):
    F = M_1 @ np.linalg.inv(M_0)
    E = 0.5*(F.T @ F - np.eye(3))
    return E


def extract_lattice_params_from_UB(UB):
    B_T_B = (UB.T) @ UB
    G = np.linalg.inv(B_T_B)
    a = np.sqrt(G[0,0])
    b = np.sqrt(G[1,1])
    c = np.sqrt(G[2,2])
    alpha = np.arccos(G[2,1]/(b*c))
    beta = np.arccos(G[2,0]/(a*c))
    gamma = np.arccos(G[1,0]/(a*b))
    a *= 2*np.pi
    b *= 2*np.pi
    c *= 2*np.pi
    lattice_params = {
        'a': a, 'b': b, 'c': c,
        'alpha': alpha, 'beta': beta, 'gamma': gamma
    }
    return lattice_params


# -----------------------
# Crystal class
# -----------------------
class Crystal:
    """
    Crystal object that stores sample metadata and provides methods for
    UB estimation, Monte Carlo uncertainty propagation, lattice extraction, etc.
    """

    def __init__(self, sample_name: str, source_wavelength: float, reflection_list: list = None):
        self.sample_name = sample_name
        self.source_wavelength = source_wavelength
        # reflection_list is a list of dicts: {'hkl': (h,k,l), 'angles_deg': (theta,omega,phi,chi), 'angles_deg_uncertainty': (...)}
        self.reflection_list = reflection_list or []

        # results (populated by methods)
        self.UB = None
        self.UB_std = None
        self.B = None
        self.U = None
        self.M = None
        self.M_std = None
        self.lattice_params = None
        self.lattice_params_std = None

    # ---- wrappers / convenience ----
    def add_reflection(self, hkl, angles_deg, angles_deg_uncertainty):
        self.reflection_list.append({
            'hkl': tuple(hkl),
            'angles_deg': tuple(angles_deg),
            'angles_deg_uncertainty': tuple(angles_deg_uncertainty)
        })

    @staticmethod
    def _smartlab_to_busing_levy_angles(angles_deg):
        theta_deg, omega_deg, phi_deg, chi_deg = angles_deg
        theta_rad = np.deg2rad(theta_deg)
        omega_rad = np.deg2rad(omega_deg - theta_deg)
        phi_rad = np.deg2rad(phi_deg)
        chi_rad = np.deg2rad(chi_deg + 90)
        return np.array([theta_rad, omega_rad, phi_rad, chi_rad])

    # ---- core algorithms ----
    def least_squares_minimisation_UB_matrix(self, reflection_list=None):
        refls = reflection_list if reflection_list is not None else self.reflection_list
        source_wavelength = self.source_wavelength

        V = np.zeros((3, len(refls)))
        Q = np.zeros((3, len(refls)))

        for i, ref in enumerate(refls):
            hkl = np.array(ref['hkl']).T
            V[:, i] = hkl
            theta_rad, omega_rad, phi_rad, chi_rad = self._smartlab_to_busing_levy_angles(ref['angles_deg'])
            q_nu = np.array([
                np.cos(omega_rad)*np.cos(chi_rad)*np.cos(phi_rad) - np.sin(omega_rad)*np.sin(phi_rad),
                np.cos(omega_rad)*np.cos(chi_rad)*np.sin(phi_rad) + np.sin(omega_rad)*np.cos(phi_rad),
                np.cos(omega_rad)*np.sin(chi_rad)
            ])
            Q[:, i] = 2*np.pi * q_nu * (2*np.sin(theta_rad)/source_wavelength)

        UB_T, residuals, rank, s = np.linalg.lstsq(V.T, Q.T, rcond=None)
        self.UB = UB_T.T
        return self.UB

    def calculate_B_from_lattice_params(self, lattice_params):
        B, rec_params = calculate_B(lattice_params)
        return B, rec_params

    def monte_carlo_experiment(self, num_simulated_exp=500, verbose=True):
        if not self.reflection_list:
            raise ValueError("No reflections provided to monte_carlo_experiment.")

        source_wavelength = self.source_wavelength
        reflection_list = self.reflection_list
        num_reflections = len(reflection_list)
        num_simulated = num_simulated_exp

        theta_err = np.zeros((num_reflections, num_simulated))
        omega_err = np.zeros((num_reflections, num_simulated))
        phi_err = np.zeros((num_reflections, num_simulated))
        chi_err = np.zeros((num_reflections, num_simulated))

        for i, reflection in enumerate(reflection_list):
            theta_err[i, :] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][0]), size=num_simulated)
            omega_err[i, :] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][1]), size=num_simulated)
            phi_err[i, :] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][2]), size=num_simulated)
            chi_err[i, :] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][3]), size=num_simulated)

        UB_matrix_stack = np.zeros((num_simulated, 3, 3))
        M_matrix_stack = np.zeros((num_simulated, 3, 3))
        lattice_params_stack = [None] * num_simulated

        for j in range(num_simulated):
            # deep copy reflections and apply random noise
            reflection_list_temp = [dict(refl) for refl in reflection_list]
            for i in range(len(reflection_list_temp)):
                old_angles = reflection_list_temp[i]['angles_deg']
                perturbed = (
                    old_angles[0] + theta_err[i, j],
                    old_angles[1] + omega_err[i, j],
                    old_angles[2] + phi_err[i, j],
                    old_angles[3] + chi_err[i, j]
                )
                reflection_list_temp[i]['angles_deg'] = perturbed

            UB = self.least_squares_minimisation_UB_matrix(reflection_list=reflection_list_temp)
            UB_matrix_stack[j] = UB
            lattice_params = extract_lattice_params_from_UB(UB)
            lattice_params_stack[j] = lattice_params
            M = generate_lattice_vector_matrix(lattice_params)
            M_matrix_stack[j] = M

        # original (no perturbation)
        UB_original = self.least_squares_minimisation_UB_matrix()
        UB_std_matrix = np.std(UB_matrix_stack, axis=0)

        lattice_params_original = extract_lattice_params_from_UB(UB_original)
        lattice_params_std = calculate_lattice_param_std_dev(lattice_params_stack)
        M_original = generate_lattice_vector_matrix(lattice_params_original)
        M_std_matrix = np.std(M_matrix_stack, axis=0)

        # Store results on the object
        self.UB = UB_original
        self.UB_std = UB_std_matrix
        B_original = scipy.linalg.cholesky((UB_original.T) @ UB_original, lower=False)
        self.U = UB_original @ np.linalg.inv(B_original)
        self.B = B_original
        self.M = M_original
        self.M_std = M_std_matrix
        self.lattice_params = lattice_params_original
        self.lattice_params_std = lattice_params_std

        if verbose == True:
            # Print human-readable output
            print('-' * 80)
            print(f'Least-squares minimisation results for {self.sample_name}')
            print('-' * 80)
            print('UB matrix')
            print_matrix_with_uncertainties(self.UB, self.UB_std)
            print('Lattice vector matrix')
            print_matrix_with_uncertainties(self.M, self.M_std)
            print('Lattice parameters (Angstroms and radians)')
            keys = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
            for key in keys:
                print(key + ': ', _format_value_uncertainty_pair(self.lattice_params[key], self.lattice_params_std[key], default_dp_for_zero_unc=3))
            print('\nLattice parameters (Angstroms and degrees)')
            for key in keys:
                if key in ('alpha', 'beta', 'gamma'):
                    print(key + ': ', _format_value_uncertainty_pair(np.rad2deg(self.lattice_params[key]), np.rad2deg(self.lattice_params_std[key]), default_dp_for_zero_unc=3))
                else:
                    print(key + ': ', _format_value_uncertainty_pair(self.lattice_params[key], self.lattice_params_std[key], default_dp_for_zero_unc=3))

        return {
            'UB': self.UB,
            'UB_std': self.UB_std,
            'M': self.M,
            'M_std': self.M_std,
            'lattice_params': self.lattice_params,
            'lattice_params_std': self.lattice_params_std
        }

    # Optional helpers for strain Monte Carlo between two Crystal instances or two M matrices
    @staticmethod
    def generate_strain_tensor_monte_carlo_uncertainty(M_0, M_1, M_0_std, M_1_std, num_simulated_exp=500):
        M_0_matrix_stack = np.zeros((num_simulated_exp, 3, 3))
        M_1_matrix_stack = np.zeros((num_simulated_exp, 3, 3))
        E_stack = np.zeros((num_simulated_exp, 3, 3))

        for k in range(num_simulated_exp):
            M_0_matrix_stack[k] = np.random.normal(loc=M_0, scale=M_0_std, size=np.shape(M_0))
            M_1_matrix_stack[k] = np.random.normal(loc=M_1, scale=M_1_std, size=np.shape(M_1))
            E_stack[k] = generate_strain_tensor(M_0_matrix_stack[k], M_1_matrix_stack[k])

        E_std = np.std(E_stack, axis=0)
        E = generate_strain_tensor(M_0, M_1)
        print('Strain matrix is (%): ')
        print_matrix_with_uncertainties(E*100, E_std*100)
        return E, E_std

    # Save / load convenience
    def save(self, filename=None):
        filename = filename or create_filename_timestamp(prefix=self.sample_name.replace(" ", "_"))
        with open(filename, "wb") as f:
            pickle.dump(self, f)
        return filename

    @staticmethod
    def load(filename):
        with open(filename, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, Crystal):
            raise TypeError("Loaded object is not a Crystal instance.")
        return obj
