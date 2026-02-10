import numpy as np
import math
import pickle 
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
import scipy.linalg



def create_filename_timestamp():
  """Creates a filename string with the current date and time.

  Returns:
    str: A filename string with the format 'YYYYMMDD_HHMMSS'.
  """
  now = datetime.now()
  timestamp = now.strftime("%Y%m%d_%H%M%S")
  filename = f"data_{timestamp}.pkl"  # You can customize the base filename and extension
  return filename


def calculate_lattice_param_std_dev(list_of_param_dicts):
    """
    Calculates the standard deviation for each lattice parameter (a, b, c, 
    alpha, beta, gamma) from a list of dictionaries.

    Args:
        list_of_param_dicts (list): A list of dictionaries, where each dictionary
                                    has keys 'a', 'b', 'c', 'alpha', 'beta', 'gamma'
                                    and numerical values.
                                    Example: [{'a': 1, 'b': 2, ...}, {'a': 1.1, 'b': 2.1, ...}]

    Returns:
        dict: A dictionary with the same keys, where each value is the
              standard deviation of the corresponding parameter across all
              input dictionaries. Returns None if the input list is empty or
              if dictionaries are missing required keys.
    """
    if not list_of_param_dicts:
        print("Input list is empty. Returning None.")
        return None

    param_keys = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    
    # Initialize lists to store values for each parameter
    param_values = {key: [] for key in param_keys}

    # Extract values from each dictionary
    for i, param_dict in enumerate(list_of_param_dicts):
        if not isinstance(param_dict, dict):
            print(f"Item at index {i} is not a dictionary. Skipping.")
            continue
        
        valid_dict = True
        for key in param_keys:
            if key not in param_dict:
                print(f"Dictionary at index {i} is missing key '{key}'. Cannot calculate standard deviations reliably. Returning None.")
                return None
            if not isinstance(param_dict[key], (int, float)):
                print(f"Value for key '{key}' in dictionary at index {i} is not numeric. Cannot calculate. Returning None.")
                return None
            param_values[key].append(param_dict[key])

    # Calculate standard deviation for each parameter
    std_devs = {}
    for key in param_keys:
        if not param_values[key]: # Should not happen if checks above are thorough
            print(f"No valid values found for parameter '{key}'.")
            std_devs[key] = np.nan # Or handle as an error
            continue
            
        # ddof=0 for population standard deviation, ddof=1 for sample standard deviation.
        # Typically for a sample of measurements, ddof=1 is used.
        # If the list represents the entire population, ddof=0.
        # Let's assume it's a sample.
        std_devs[key] = np.std(param_values[key], ddof=1) if len(param_values[key]) > 1 else 0.0

    return std_devs

def _format_value_uncertainty_pair(value, uncertainty_val, default_dp_for_zero_unc=3):
    """
    Formats a single (value, uncertainty) pair according to specific rounding rules:
    - Uncertainty is rounded to one significant figure.
    - Value is rounded to the same decimal place as the rounded uncertainty.
    """
    if not (np.isfinite(value) and np.isfinite(uncertainty_val)):
        return f"{value} ± {uncertainty_val}" # Handle non-finite numbers as is

    if uncertainty_val < 0:
        # Uncertainties should ideally be non-negative.
        # Consider raising a ValueError or handling as per specific requirements.
        val_str_err = f"{value:.{default_dp_for_zero_unc}f}"
        return f"{val_str_err} ± {uncertainty_val} (Error: Negative Uncertainty)"

    if np.isclose(uncertainty_val, 0.0):
        # Handle zero uncertainty: format value and uncertainty to default decimal places
        val_str = f"{value:.{default_dp_for_zero_unc}f}"
        unc_str = f"{0.0:.{default_dp_for_zero_unc}f}"
        return f"{val_str} ± {unc_str}"

    # Determine exponent of the uncertainty to find its first significant digit's place
    exponent_orig = math.floor(math.log10(uncertainty_val))
    
    # Round uncertainty to one significant figure
    # Scale uncertainty so its first digit is in the units place, round, then scale back
    scaled_uncertainty = uncertainty_val / (10**exponent_orig) 
    rounded_scaled_uncertainty = np.round(scaled_uncertainty) # Rounds to 0 decimal places (nearest integer)

    exponent_final = exponent_orig
    # Adjust if rounding made significand effectively 10 (e.g., 9.5 rounds to 10, 0.95 rounds to 1.0 with exponent change)
    if np.isclose(rounded_scaled_uncertainty, 10.0) and scaled_uncertainty < 9.9999999995: 
        rounded_scaled_uncertainty = 1.0
        exponent_final += 1
    
    rounded_uncertainty = rounded_scaled_uncertainty * (10**exponent_final)

    # Determine decimal places for rounding the value and for string formatting
    # dp_for_rounding_value determines the decimal place for np.round
    # e.g., 2 for 0.0X, 0 for X.Y, -1 for XY.0
    dp_for_rounding_value = -int(exponent_final) 
    
    # dp_for_string_format is how many decimal places to show in the f-string (non-negative)
    dp_for_string_format = max(0, dp_for_rounding_value)
    
    # Round the value to the determined precision
    # np.round handles positive (decimal places) and negative (powers of 10) correctly
    value_rounded = np.round(value, dp_for_rounding_value)
    
    # Format strings
    val_str = f"{value_rounded:.{dp_for_string_format}f}"
    unc_str = f"{rounded_uncertainty:.{dp_for_string_format}f}"
    
    return f"{val_str} ± {unc_str}"

def print_matrix_with_uncertainties(values_matrix, uncertainties_matrix, default_dp_for_zero_unc=1):
    """
    Prints a 2D matrix where each element is formatted as 'value ± uncertainty'.
    Uncertainty is rounded to one significant figure, and the value is rounded
    to the same decimal place.

    Args:
        values_matrix (np.ndarray): A 2D NumPy array of numerical values.
        uncertainties_matrix (np.ndarray): A 2D NumPy array of the corresponding
                                          uncertainties (must be the same shape as
                                          values_matrix).
        default_dp_for_zero_unc (int): The number of decimal places to display for
                                       both value and uncertainty if the uncertainty
                                       is exactly zero.
    """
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

def print_matrix(M):
    '''Print numpy arrays in a visually pleasing way'''
    print(np.array_str(M, max_line_width=50, precision=6, suppress_small=True))

def degrees_to_radians(degrees):
    """Converts degrees to radians."""
    return degrees * np.pi / 180.0

def calculate_G_tensor(lattice_params):
    '''
    Input a lattice_params dictionary like the following:
    {'a': 4.7587, 'b': 4.7587, 'c': 13.12, 'alpha': 1.5707963267948966, 'beta': 1.5707963267948966, 'gamma': 2.0943951023931953}
    Lattice params must be in rads, Checked against Paolo's code and this works!
    '''
    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']
    G_tensor = np.array([[a**2,a*b*np.cos(gamma),a*c*np.cos(beta)],
                        [a*b*np.cos(gamma),b**2,b*c*np.cos(alpha)],
                        [a*c*np.cos(beta),b*c*np.cos(alpha),c**2]])
    return G_tensor


def calculate_G_star_tensor(lattice_params):
    '''
    Input a lattice_params dictionary like the following:
    {'a': 4.7587, 'b': 4.7587, 'c': 13.12, 'alpha': 1.5707963267948966, 'beta': 1.5707963267948966, 'gamma': 2.0943951023931953}
    Lattice params must be in rads
    Checked against Paolo's code and this works!
    '''
    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']
    G_star_tensor = np.array([[a**2,a*b*np.cos(gamma),a*c*np.cos(beta)],
                             [a*b*np.cos(gamma),b**2,b*c*np.cos(alpha)],
                             [a*c*np.cos(beta),b*c*np.cos(alpha),c**2]])
    return ((2*np.pi)**2)*np.linalg.inv(G_star_tensor)
    
def calculate_B(lattice_params):
    '''
    Using Paolo's code
    Input a lattice_params dictionary like the following:
    {'a': 4.7587, 'b': 4.7587, 'c': 13.12, 'alpha': 1.5707963267948966, 'beta': 1.5707963267948966, 'gamma': 2.0943951023931953}
    '''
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
                 [0, 0, 2*np.pi/c]])
    return B, rec_params

def generate_lattice_vector_matrix(lattice_params):
    '''
    Generates a matrix where each column is the lattice vector.
    This is used to calculate strain when compared against another unstrained lattice vector matrix
    See page 47 of lab book 4
    '''
    a = lattice_params['a']; b = lattice_params['b']; c = lattice_params['c']
    alpha = lattice_params['alpha']; beta = lattice_params['beta']; gamma = lattice_params['gamma']

    cx = c*np.cos(beta)
    cy = c*(np.cos(alpha)-np.cos(beta)*np.cos(gamma))/np.sin(gamma)
    cz = np.sqrt(c**2 - cx**2 - cy**2)
    M = np.array([[a,b*np.cos(gamma),cx],
                  [0,b*np.sin(gamma),cy],
                  [0,     0,         cz]])
    return M

def generate_strain_tensor(M_0, M_1):
    '''
    Takes two lattice vector matrix (defined above)
    M_0 - the unstrained case
    M_1 - the strained case
    '''
    F = M_1 @ np.linalg.inv(M_0) #The strain gradient tensor
    E = 0.5*(F.T @ F - np.eye(3)) # The Lagrangian strain tensor
    return E

def extract_lattice_params_from_UB(UB):
    '''
    Extracts a, b, c and alpha, beta, gamma from a UB matrix.
    Gives the correct answer from Paolo's UB matrix
    '''
    B_T_B = (UB.T)@UB #This also equals G*
    G = np.linalg.inv(B_T_B)
    a = np.sqrt(G[0,0])
    b = np.sqrt(G[1,1])
    c = np.sqrt(G[2,2])
    alpha = np.arccos(G[2,1]/(b*c))
    beta = np.arccos(G[2,0]/(a*c))
    gamma = np.arccos(G[1,0]/(a*b))
    a = a*2*np.pi
    b = b*2*np.pi
    c = c*2*np.pi
    lattice_params = {}
    lattice_params['a'] = a; lattice_params['b'] = b; lattice_params['c'] = c;
    lattice_params['alpha'] = alpha; lattice_params['beta'] = beta; lattice_params['gamma'] = gamma;
    return lattice_params

def SmartLab_to_Busing_Levy_angles(ref_data):
    '''Input Smartlab angles in degrees as a dictionary
    Output angles in Busing-Levy convention 
    'Angle Calculations for 3- and 4- Circle X-ray and Neutron Diffractometers' WILLIAM R. BUSING AND HENRI A. LEVY Acta Cryst. (1967). 22, 457 
    '''
    theta_deg, omega_deg, phi_deg, chi_deg = ref_data['angles_deg']

    theta_rad = np.deg2rad(theta_deg)
    omega_rad = np.deg2rad(omega_deg - theta_deg)
    phi_rad = np.deg2rad(phi_deg)
    chi_rad = np.deg2rad(chi_deg+90)
    
    return np.array([theta_rad, omega_rad, phi_rad, chi_rad])


def calculate_UB_from_two_reflections(lattice_params, wavelength, reflection1_data, reflection2_data):
    """
    Calculates U and UB matrices from two reflections, assuming known lattice_params.
    """

    B_matrix, rec_params = calculate_B(lattice_params)
    #print("B Matrix (known lattice):\n")
    #print_matrix(B_matrix)

    a_star = rec_params['a_star']; b_star = rec_params['b_star']; c_star = rec_params['c_star']
    alpha_star = rec_params['alpha_star']; beta_star = rec_params['beta_star']; gamma_star = rec_params['gamma_star']
    
    reflections_processed = []

    for i, ref_data in enumerate([reflection1_data, reflection2_data]):
        hkl = np.array(ref_data['hkl']).reshape(3, 1)
        
        '''
        Conversions according to Paolo's fconv_R_to_B
        This converts SmartLab (R) to Busing-Levy convention (BL or B)
        '''
        theta_rad, omega_rad, phi_rad, chi_rad = SmartLab_to_Busing_Levy_angles(ref_data)


        '''Where did this come from??? - I took this from Paolo's mathematica code function 'fu
        q_nu represents some kind of vector. We later generate an orthornormal basis set using this.'''
        q_nu = np.array([np.cos(omega_rad)*np.cos(chi_rad)*np.cos(phi_rad) - np.sin(omega_rad)*np.sin(phi_rad),
                        np.cos(omega_rad)*np.cos(chi_rad)*np.sin(phi_rad) + np.sin(omega_rad)*np.cos(phi_rad),
                        np.cos(omega_rad)*np.sin(chi_rad)])
        x_c = B_matrix @ hkl
        reflections_processed.append({'q_nu': q_nu, 'x_c': x_c})
    '''Good'''
    x_c1 = reflections_processed[0]['x_c']; x_c2 = reflections_processed[1]['x_c']
    norm_xc1 = np.linalg.norm(x_c1)
    if norm_xc1 < 1e-9: raise ValueError("x_c1 (B*hkl_1) has zero norm.")
    t1_c = x_c1 / norm_xc1
    cross_prod_c = np.cross(x_c1.flatten(), x_c2.flatten())
    norm_cross_c = np.linalg.norm(cross_prod_c)
    if norm_cross_c < 1e-9: raise ValueError("x_c1 and x_c2 are collinear.")
    t3_c = (cross_prod_c / norm_cross_c).reshape(3,1)
    t2_c = np.cross(t3_c.flatten(), t1_c.flatten()).reshape(3,1)

    '''t1_c, t2_c, t3_c now form a normal basis set because that's how we constructed it'''
    T_c = np.hstack((t1_c, t2_c, t3_c))


    '''Good'''
    q_nu1 = reflections_processed[0]['q_nu']; q_nu2 = reflections_processed[1]['q_nu']
    norm_qnu1 = np.linalg.norm(q_nu1)
    if norm_qnu1 < 1e-9: raise ValueError("q_nu1 has zero norm.")
    t1_nu = q_nu1 / norm_qnu1
    cross_prod_nu = np.cross(q_nu1.flatten(), q_nu2.flatten())
    norm_cross_nu = np.linalg.norm(cross_prod_nu)
    if norm_cross_nu < 1e-9: raise ValueError("q_nu1 and q_nu2 are collinear.")
    t3_nu = (cross_prod_nu / norm_cross_nu)
    t2_nu = np.cross(t3_nu.flatten(), t1_nu.flatten())
    T_nu = np.array([[t1_nu[0],t2_nu[0],t3_nu[0]],
                   [t1_nu[1],t2_nu[1],t3_nu[1]],
                   [t1_nu[2],t2_nu[2],t3_nu[2]]])
    
    U_matrix = T_nu @ T_c.T
    det_U = np.linalg.det(U_matrix)
    #print(f"Determinant of U: {det_U:.4f}")
    if not np.isclose(det_U, 1.0):
        '''Since U represents a rotation it must have a determinant of +1'''
        print("Warning: Determinant of U is not +1.")
        if np.isclose(det_U, -1.0): print("  U matrix might represent a reflection.")
    
    UB_matrix = U_matrix @ B_matrix
    return U_matrix, B_matrix, UB_matrix




def least_squares_minimisation_UB_matrix(crystal_info_dict):
    '''Calculates the UB matrix using least_square minimisation
    Input a list of dictionary entries (one for each diffraction spot) of the following form:
    {'hkl': (1, 0, 10), 'angles_deg': (38.42925, 20.93, 0, 0), 'angles_deg_uncertainty': (0.002, 0.002, 0.1, 0.1)}
    Outputs the UB matrix for the Rigaku Smartlab.

    This also assumes you have a triclinic crystal (the lowest symmetry unit cell). 
    If you can assume some aspects of the unit cell e.g. cubic, you may be able to perform a better UB matrix refinement. 
    This would have to be done using scipy minimise with constraints on relationships between the lattice parameters.
    '''
    source_wavelength = crystal_info_dict['source_wavelength']
    reflection_list = crystal_info_dict['reflection_list']
    
    V = np.zeros((3,len(reflection_list)))
    Q = np.zeros((3,len(reflection_list)))
    
    for i in range(len(reflection_list)):
        hkl = np.array(reflection_list[i]['hkl']).T
        #print(hkl)
        V[:,i] = hkl
        ref_data = reflection_list[i]
        #print(ref_data)
        theta_rad, omega_rad, phi_rad, chi_rad = SmartLab_to_Busing_Levy_angles(ref_data)
    
        '''Where did this come from??? - I took this from Paolo's mathematica code function 'fu
        q_nu represents some kind of vector. We later generate an orthornormal basis set using this.
        I believe this is (1/2pi)*R^-1 * Q
        '''
        q_nu = np.array([np.cos(omega_rad)*np.cos(chi_rad)*np.cos(phi_rad) - np.sin(omega_rad)*np.sin(phi_rad),
                        np.cos(omega_rad)*np.cos(chi_rad)*np.sin(phi_rad) + np.sin(omega_rad)*np.cos(phi_rad),
                        np.cos(omega_rad)*np.sin(chi_rad)])
        #print('hkl ', hkl)
        #print('q_nu ', q_nu)
        Q[:,i] = 2*np.pi*q_nu*(2*np.sin(theta_rad)/source_wavelength)
    
    #print(V)
    #print(Q)
    
    
    UB_T, residuals, rank, s = np.linalg.lstsq(V.T, Q.T, rcond=None)
    return UB_T.T

def monte_carlo_experiment(crystal_info_dict):
    '''
    This function now accepts a crystal_info_dict containing everything known about the crystal.
    From a given reflection list, containing information about each reflection:
    [{'hkl': (1, 0, 10), 'angles_deg': (38.42925, 20.93, 0, 0), 'angles_deg_uncertainty': (0.002, 0.002, 0.1, 0.1)}, {...}, {...}]
    First generate a 2D array of random numbers representing the random errors (we assume each reflection can have a different uncertainty)
    Now for each simulated measurement calculate the UB matrix and the lattice vector matrix.
    Finally return a dataset consisting of a pickle file of the measurement.
    '''
    source_wavelength = crystal_info_dict['source_wavelength']
    reflection_list = crystal_info_dict['reflection_list']

    #print('Reflection list')
    #for reflection in reflection_list: #Reflection list is actually a list of dictionaries
    #    print(reflection)
    num_simulated_exp = 500
    num_reflections = len(reflection_list)
    
    #(theta, omega, phi, chi)
    theta_err = np.zeros((num_reflections, num_simulated_exp))
    omega_err = np.zeros((num_reflections, num_simulated_exp))
    phi_err = np.zeros((num_reflections, num_simulated_exp))
    chi_err = np.zeros((num_reflections, num_simulated_exp))

    UB_matrix_stack = np.zeros((num_simulated_exp, 3, 3))
    M_matrix_stack = np.zeros((num_simulated_exp, 3, 3))
    lattice_params_stack = [{}] * num_simulated_exp
    
    for i in range(0,len(reflection_list)):
        reflection = reflection_list[i]
        theta_err[i,:] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][0]), size=num_simulated_exp)
        omega_err[i,:] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][1]), size=num_simulated_exp)
        phi_err[i,:] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][2]), size=num_simulated_exp)
        chi_err[i,:] = np.random.normal(loc=0, scale=(reflection['angles_deg_uncertainty'][3]), size=num_simulated_exp)
        
    for j in range(0, num_simulated_exp):
        #print(i)
        reflection_list_temp = [dict(refl) for refl in reflection_list] #reflection_list.copy() #Make a copy of the reflection list of dictionaries, .copy() makes a shallow copy, so we need to make sure we copy each dictionary too.
        
        '''Modify the reflection_list to include the random error'''
        for i in range(0,len(reflection_list_temp)):
            old_angles = reflection_list_temp[i]['angles_deg']
            old_angles_plus_error = (old_angles[0]+theta_err[i,j], old_angles[1]+omega_err[i,j], old_angles[2]+phi_err[i,j], old_angles[3]+chi_err[i,j])
            reflection_list_temp[i]['angles_deg'] = old_angles_plus_error

        crystal_info_dict_temp = {'source_wavelength':source_wavelength, 'reflection_list':reflection_list_temp}
        UB = least_squares_minimisation_UB_matrix(crystal_info_dict_temp)
        UB_matrix_stack[j] = UB

        lattice_params = extract_lattice_params_from_UB(UB)
        lattice_params_stack[j] = lattice_params
        
        M = generate_lattice_vector_matrix(lattice_params)
        M_matrix_stack[j] = M

    
    print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -')
    print('Least-squares minimisation results for '+crystal_info_dict['Sample_name'])
    print('- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -')
    UB_original = least_squares_minimisation_UB_matrix(crystal_info_dict)
    UB_std_matrix = np.std(UB_matrix_stack, axis=0)

    lattice_params_original = extract_lattice_params_from_UB(UB_original)
    lattice_params_std = calculate_lattice_param_std_dev(lattice_params_stack)
    M_original = generate_lattice_vector_matrix(lattice_params_original)
    M_std_matrix = np.std(M_matrix_stack, axis=0)
    
    print('UB matrix')
    print_matrix_with_uncertainties(UB_original, UB_std_matrix)
    print('Lattice vector matrix')
    print_matrix_with_uncertainties(M_original, M_std_matrix)
    print('Lattice parameters (Angstroms and radians)')
    param_keys = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    for key in param_keys:
        print(key+': ', _format_value_uncertainty_pair(lattice_params_original[key], lattice_params_std[key], default_dp_for_zero_unc=3))
    print('\n Lattice parameters (Angstroms and degrees)')
    for key in param_keys:
        if key =='alpha' or key =='beta' or key =='gamma':
            print(key+': ', _format_value_uncertainty_pair(np.rad2deg(lattice_params_original[key]), np.rad2deg(lattice_params_std[key]), default_dp_for_zero_unc=3))
        else:
            print(key+': ', _format_value_uncertainty_pair(lattice_params_original[key], lattice_params_std[key], default_dp_for_zero_unc=3))

          
    '''Put all these calculated parameters into the crystal_info_dict'''
    crystal_info_dict['UB'] = UB_original
    crystal_info_dict['UB_std'] = UB_std_matrix
    B_original = scipy.linalg.cholesky((UB_original.T)@UB_original,lower=False)
    crystal_info_dict['U'] = UB_original@np.linalg.inv(B_original)
    crystal_info_dict['M'] = M_original
    crystal_info_dict['M_std'] = M_std_matrix
    crystal_info_dict['lattice_params'] = lattice_params_original
    crystal_info_dict['lattice_params_std'] = lattice_params_std
    
    #return {'M':M_original, 'M_std':M_std_matrix, 'UB':UB_original, 'UB_std':UB_std_matrix, 'lattice_params':lattice_params}


    def generate_strain_tensor_monte_carlo_uncertainty(M_0, M_1, M_0_std, M_1_std):
        '''
        Takes two lattice vector matrix (defined above)
        M_0 - the unstrained case
        M_1 - the strained case

        And standard deviation matricies (these are returned by the monte_carlo_experiment function)
        M_0_std
        M_1_std
        '''
        num_simulated_exp = 500
        
        '''Generate empty matricies'''
        M_0_matrix_stack = np.zeros((num_simulated_exp, 3, 3))
        M_1_matrix_stack = np.zeros((num_simulated_exp, 3, 3))

        E_stack = np.zeros((num_simulated_exp, 3, 3))
        
        '''Generate the simulated M matricies and the simulated strain matrix stack'''
        for k in range(0,num_simulated_exp):
            M_0_matrix_stack[k] = np.random.normal(loc=M_0, scale=M_0_std, size=np.shape(M_0))
            M_1_matrix_stack[k] = np.random.normal(loc=M_1, scale=M_1_std, size=np.shape(M_1))
            E_stack[k] = generate_strain_tensor(M_0_matrix_stack[k], M_1_matrix_stack[k])

        E_std = np.std(E_stack, axis=0)
        E = generate_strain_tensor(M_0, M_1)
        print('Strain matrix is (%): ')
        print_matrix_with_uncertainties(E*100, E_std*100)
        return E, E_std