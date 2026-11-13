import TopoSPAM
import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.spatial import KDTree



EF_FAMILY_GLOBAL = np.sqrt(7)/4
R_FAMILY_GLOBAL = 0.1
DEFAULT_S_THRESHOLD = 0.05

def __init_global_vars__():
    """Initialize module-level strain pattern global parameters to default values."""
    global AMP, TOP_DIFF, C, R, A, FIXED
    set_AMP(1)
    set_TOP_DIFF(1)
    set_C(1)
    set_R(1)
    set_A(1)
    set_FIXED(False)

def __cart2pol__(x,y):
    """Convert 2D Cartesian coordinates (x, y) to polar coordinates (rho, phi)."""
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y,x)
    return (rho,phi)

def __pol2cart__(rho,phi):
    """Convert 2D polar coordinates (rho, phi) to Cartesian coordinates (x, y)."""
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    return (x,y)


def right_ellipse_equation_for_s(s_val, x, y, c0, ef, R, typ='R'):
    """
    Computes the value of the implicit ellipse equation F(x, y, s) = 0 for a
    given point (x, y) and a specific parameter s_val.

    This function defines a family of ellipses where all members share a common
    **fixed right focus at (c0, 0)** in the canonical coordinate system. The family
    is also characterized by a target eccentricity (ef) for the s=1 ellipse.
    The s_val parameter continuously transforms the ellipse within this family,
    influencing its size, its eccentricity, and the position of its left focus.

    Args:
        s_val (float): The dimensionless shape parameter 's' (ranging from 0 to 1),
                       which defines a specific ellipse within the family.
        x (float): The x-coordinate of the point in the canonical system.
        y (float): The y-coordinate of the point in the canonical system.
        c0 (float): The characteristic focal distance that defines the position of the
                    fixed right focus (at +c0) and the extent of the s=1 ellipse.
        ef (float): The eccentricity parameter of the ellipse family, specifically
                    defining the eccentricity of the s=1 ellipse (0 < ef < 1).
        R (float, optional): The radius of the initial circle at s=0 for the 'R' type
                             ellipses. This parameter is not used when typ is 'reg'.
                             Defaults to 0.0, but a valid positive value must be provided
                             for typ='R'.
        typ (str, optional): Specifies the type of ellipse family.
                             'R': Polynomial model with an initial circle of radius R.
                             'reg': Point-like initial circle model with non-polynomial terms.
                             Defaults to 'R'.

    Returns:
        float: The computed value of the ellipse equation (LHS - 1).
               A large positive value (1e10) is returned if s_val is outside
               its valid range or if the calculated squared semi-axes (a^2 or b^2)
               are non-positive.
    """
    # Restrict s_val to the plausible range (0, 1] for the solver
    if not (1e-10 <= s_val <= 1.0):
        return 1e10

    center_x_val = c0 * (1 - s_val)

    if typ == 'R':
        if R <= 0:  # R must be a positive radius for this model
            return 1e10

        M = c0 / ef - R
        a_squared_denom = (M * s_val + R) ** 2
        b_squared_denom = a_squared_denom - (s_val * c0) ** 2

    else:
        a_squared_denom = (c0 / ef) ** 2 * s_val ** (2 * ef)
        term1 = s_val ** (2 * (ef - 1)) / (ef ** 2)
        term2 = 1.0
        b_squared_denom = (c0 ** 2) * (s_val ** 2) * (term1 - term2)

    # Check for valid denominators (must be positive for a real ellipse)
    if a_squared_denom < 1e-23 or b_squared_denom < 1e-23:
        return 1e10

    equation_value = ((x - center_x_val) ** 2 / a_squared_denom) + \
                     (y ** 2 / b_squared_denom) - 1

    return equation_value

def left_ellipse_equation_for_s(s_val, x, y, c0, ef, R, typ='R'):
    """
    Computes the value of the implicit ellipse equation $F(x, y, s) = 0$ at a given point
    $(x, y)$ for a specific parameter $s_{val}$.

    This function defines a **family of ellipses** where all members share a common left
    focus at $(-c_0, 0)$ (in the canonical coordinate system). The family is also
    characterized by a target eccentricity ($e_f$) for the $s=1$ ellipse.
    The `s_val` parameter continuously transforms the ellipse within this family,
    influencing its size, its eccentricity, and the position of its right focus.

    It is assumed that the input coordinates $(x, y)$ are already transformed
    into the **canonical coordinate system** of the ellipse family, meaning
    any external center offset of the point cloud has been applied prior
    to calling this function.

    Args:
        s_val (float): The dimensionless shape parameter 's' (ranging from 0 to 1),
                       which defines a specific ellipse within the family.
        x (float): The x-coordinate of the point in the canonical system.
        y (float): The y-coordinate of the point in the canonical system.
        c0 (float): The characteristic focal distance that defines the position of the
                    fixed left focus (at -c0) and the extent of the s=1 ellipse.
        ef (float): The eccentricity parameter of the ellipse family, specifically
                    defining the eccentricity of the s=1 ellipse.
        R (float): A specific parameter for the 'R' type ellipses. This parameter
                   is not used when `typ` is 'reg'.
        typ (str): Specifies the type of ellipse family. Accepted values are
                   'R' (Type 'R') or 'reg' (regular/classical type).

    Returns:
        float: The computed value of the ellipse equation (LHS - 1).
               A large positive value (1e10) is returned if `s_val` is outside
               its valid range (0, 1] or if the calculated squared semi-axes
               ($a^2$ or $b^2$) are non-positive, indicating a degenerate or
               mathematically invalid ellipse for the given parameters.
    """
    # Restrict s_val to the plausible range (0, 1] for the solver
    if not (1e-10 <= s_val <= 1.0):
        return 1e10

    center_x_val = (s_val - 1) * c0
    if typ == 'R':
        M = c0 / ef - R
        a_squared_denom = (M * s_val + R) ** 2
        b_squared_denom = a_squared_denom - (s_val * c0) ** 2
    else:
        a_squared_denom = (c0 / ef) ** 2 * s_val ** (2 * ef)
        term1 = s_val ** (2 * (ef - 1)) / (ef ** 2)
        term2 = 1.0
        b_squared_denom = (c0 ** 2) * (s_val ** 2) * (term1 - term2)

    # Check for valid denominators (must be positive for a real ellipse)
    if a_squared_denom < 1e-23 or b_squared_denom < 1e-23:
        return 1e10

    equation_value = ((x - center_x_val) ** 2 / a_squared_denom) + \
                     (y ** 2 / b_squared_denom) - 1

    return equation_value



def get_ellipse_s(x, y, c0, ef, R, typ='R', s_threshold=DEFAULT_S_THRESHOLD, centre_offset = (0,0), fix = 'right'):
    """
    Determine the dimensionless ellipse family parameter `s` for a given 2D point `(x, y)`.

    Transforms `(x, y)` into the canonical coordinate system using `centre_offset`.
    If the canonical point falls inside the inner boundary ellipse defined by `s_threshold`,
    `0.0` is returned to avoid focus singularities. Otherwise, `fsolve` solves for `s` in
    `(0, 1]` using either `right_ellipse_equation_for_s` (`fix='right'`) or
    `left_ellipse_equation_for_s` (`fix='left'`).

    The ellipse family shares a common fixed focus (at `(+c0, 0)` for `fix='right'` or
    `(-c0, 0)` for `fix='left'`) and reaches eccentricity `ef` at `s = 1`.

    Args:
        x (float): x-coordinate of the point in the original coordinate system.
        y (float): y-coordinate of the point in the original coordinate system.
        c0 (float): Characteristic half-focal distance of the `s = 1` ellipse.
        ef (float): Eccentricity of the `s = 1` ellipse (`0 < ef < 1`).
        R (float): Initial circle radius at `s = 0` for `typ='R'` (unused when `typ='reg'`).
        typ (str, optional): Ellipse family parameterization (`'R'` or `'reg'`). Defaults to `'R'`.
        s_threshold (float, optional): Inner boundary `s` cutoff below which `0.0` is returned.
            Defaults to `DEFAULT_S_THRESHOLD`.
        centre_offset (tuple, optional): `(offset_x, offset_y)` subtracted from `(x, y)` to center
            the canonical coordinate system. Defaults to `(0, 0)`.
        fix (str, optional): Which focus is held fixed across the family (`'right'` at `(+c0, 0)`
            or `'left'` at `(-c0, 0)`). Defaults to `'right'`.

    Returns:
        float: Solved parameter `s` in `[0.0, 1.0]`, or `np.nan` if the threshold ellipse is
            degenerate or `fsolve` fails to converge to a valid solution.
    """

    x = x - centre_offset[0]
    y = y - centre_offset[1]
    if fix == 'right':
        center_x_thresh = c0 * (1 - s_threshold)
    elif fix == 'left':
        center_x_thresh = (s_threshold - 1) * c0
    else:
        raise ValueError('Invalid fix mode')

    if typ == 'R':
        M_thresh = c0 / ef - R
        a_sq_thresh = (M_thresh * s_threshold + R) ** 2
        b_sq_thresh = a_sq_thresh - (s_threshold * c0) ** 2
    else:
        a_sq_thresh = (c0 / ef) ** 2 * s_threshold ** (2 * ef)
        term1_thresh = s_threshold ** (2 * (ef - 1)) / (ef ** 2)
        b_sq_thresh = (c0 ** 2) * (s_threshold ** 2) * (term1_thresh - 1.0)

    # Ensure the threshold ellipse itself is valid.
    if a_sq_thresh <= 1e-17 or b_sq_thresh <= 1e-17:
        return np.nan

    # Check if the point (x,y) is inside the boundary ellipse.
    point_check_value = ((x - center_x_thresh) ** 2 / a_sq_thresh) + (y ** 2 / b_sq_thresh)
    if point_check_value < 1.0:
        s = 0.0
        return s

    if fix == 'right':
        ellipse_equation_for_s = right_ellipse_equation_for_s
    elif fix == 'left':
        ellipse_equation_for_s = left_ellipse_equation_for_s
    else:
        raise ValueError('Invalid fix mode')

    try:
        s_initial_guess = 0.01  # Start guess just above the threshold
        s_found_array, infodict, ier, msg = fsolve(
            ellipse_equation_for_s, s_initial_guess,
            args=(x, y, c0, ef, R, typ),
            xtol=1e-8, maxfev=5000, full_output=True
        )

        s = s_found_array[0]
        check_value = ellipse_equation_for_s(s, x, y, c0, ef, R, typ)
        if not (1==1 and abs(check_value) < 1e-1):
            if s>0.95 and check_value<1.0:
                return 1.0
            print(f"DEBUG: at ({np.round(x,3),np.round(y,3)}) due to s not in range or check: (s={np.round(s,4)}, check_value={np.round(check_value,2)})")
            return np.nan
        if s>1:
            s = 1.0
    except Exception as e:
        return np.nan

    return s



def const_expansion(x1,x2,x3,stack):
    """
    Return a constant expansion strain factor based on the layer stack.

    Parameters:
    x1, x2, x3 (float): Spatial coordinates (unused).
    stack (str): Layer identifier ('top', 'bottom', 'basal-bottom', or 'basal-top').

    Returns:
    float: Constant expansion factor (`TOP_DIFF * AMP` for 'top', `AMP` for 'bottom', `1` for basal layers).
    """
    global AMP, TOP_DIFF
    if stack == 'top':
        return TOP_DIFF * AMP
    elif stack == 'bottom':
        return AMP
    elif stack in ['basal-bottom', 'basal-top']:
        return 1
    raise ValueError("stack is not top or bottom")

def const_contraction(x1,x2,x3,stack):
    """
    Return a constant contraction strain factor (reciprocal of `const_expansion`).

    Parameters:
    x1, x2, x3 (float): Spatial coordinates (unused).
    stack (str): Layer identifier ('top', 'bottom', 'basal-bottom', or 'basal-top').

    Returns:
    float: Constant contraction factor (`1 / (TOP_DIFF * AMP)` for 'top', `1 / AMP` for 'bottom', `1` for basal layers).
    """
    global AMP, TOP_DIFF
    if stack == 'top':
        return 1/(TOP_DIFF * AMP)
    elif stack == 'bottom':
        return 1/AMP
    elif stack in ['basal-bottom', 'basal-top']:
        return 1
    raise ValueError("stack is not top or bottom")


def unit(x1,x2,x3,stack):
    """Return unit strain (1, no deformation) for any coordinate and stack."""
    return 1

def sphere(x1,x2,x3,stack):
    r"""
    Calculate the isotropic conformal strain factor for a spherical cap pattern.

    Evaluates ``A * AMP / (A**2 + R * x1**2)`` in cylindrical/polar coordinates
    (scaled by `TOP_DIFF` when `stack == 'top'`).

    Parameters:
    x1 (float): Radial distance of the point from the origin (rho).
    x2 (float): Azimuthal angle (phi, unused).
    x3 (float): Vertical coordinate (z, unused).
    stack (str): Layer identifier (e.g., `'top'`, `'bottom'`). If `'top'`, the strain
        factor is multiplied by `TOP_DIFF`.

    Globals:
    AMP (float): Target radius scaling factor (:math:`R = \alpha R_0`).
    A (float): Cap angle / height parameter (:math:`A = \frac{R}{\alpha} \cot(\theta / 2)`).
    R (float): Radial rescaling factor in the denominator.
    TOP_DIFF (float): Additional scaling factor applied when `stack == 'top'`.

    Returns:
    float: Target strain factor at the given coordinates.
    """
    global AMP, A, R
    a = A
    rescale = R
    AMP *= 1
    if stack == 'top':
        return TOP_DIFF*a*AMP/(a**2+rescale*x1**2)
    elif stack == 'bottom':
        return a*AMP/(a**2+rescale*x1**2) 
    else:
        return a*AMP/(a**2+rescale*x1**2)

def shifted_encaspulated_ellipse_grad(x1, x2, x3, stack):
    """
    Calculate the conformal strain factor along the shifted encapsulated ellipse family (`sc_ellipse`).

    Expects centered Cartesian coordinates `(x1, x2) = (x, y)` (matching `Params.nematic_coordinates = "sc_ellipse"`),
    looks up the precomputed ellipse family parameter `s` in `NODE2S_DICT[(x1, x2)]`, and evaluates
    ``A * AMP / (A**2 + R * s**2)``.

    Parameters:
    x1 (float): Centered Cartesian x-coordinate.
    x2 (float): Centered Cartesian y-coordinate.
    x3 (float): Vertical z-coordinate (unused).
    stack (str): Layer identifier (`'top'`, `'bottom'`, `'basal-top'`, etc.).
        Returns `1.0` if `'basal-top'` is in `stack`, and scales by `TOP_DIFF` if `stack == 'top'`.

    Globals:
    AMP (float): Strain amplitude parameter.
    A (float): Cap angle / height parameter in the spherical-cap-like profile.
    R (float): Rescaling factor multiplying `s**2` in the denominator.
    TOP_DIFF (float): Additional scaling factor applied when `stack == 'top'`.
    C (tuple): `(xc, yc, c)` center/focal tuple (unpacked; lookup uses `NODE2S_DICT`).
    NODE2S_DICT (dict): Mapping from centered `(x, y)` coordinates to precomputed `s` values.

    Returns:
    np.float64 or float: Target strain factor at `(x1, x2)`, `1.0` for `'basal-top'`,
        or `np.nan` if `s` is `NaN`.
    """
    global AMP, A, R, TOP_DIFF
    global C
    global EF_FAMILY_GLOBAL, R_FAMILY_GLOBAL
    global NODE2S_DICT

    a = A
    rescale = R
    xc, yc, c = C
    R_FAMILY_GLOBAL = 0.1
    if 'basal-top' in stack:
        return np.float64(1)
    x_cart, y_cart = x1,x2
    s_found = NODE2S_DICT[(x_cart, y_cart)]
    if np.isnan(s_found):
        return np.nan

    denominator = a**2 + rescale * s_found**2
    displacement = np.float64(a * AMP / denominator)

    if stack == 'top':
        return TOP_DIFF * displacement
    elif stack == 'bottom':
        return displacement
    else:
        return displacement


def azimuthal_grad_sphere(x1,x2,x3,stack):
    """
    Calculate the azimuthal gradient strain factor for a spherical cap (base case).

    Parameters:
    x1 (float): Radial coordinate (r).
    x2, x3 (float): Angular/vertical coordinates (unused).
    stack (str): Layer identifier ('top', 'bottom', or 'uniform').

    Returns:
    float: Azimuthal strain factor ``AMP * sqrt(1 - (x1 / R)**2)`` (scaled by `TOP_DIFF` for 'top').
    """
    global AMP
    global TOP_DIFF
    if stack == 'top':
        return AMP*TOP_DIFF*(np.sqrt(1-(x1/R)**2))
    elif stack == 'bottom':
        return AMP*np.sqrt(1-(x1/R)**2)
    elif stack == 'uniform':
        return AMP*np.sqrt(1-(x1/R)**2)

def radial_grad_sphere(x1,x2,x3,stack):
    """
    Calculate the radial gradient strain factor for a spherical cap (reciprocal of `azimuthal_grad_sphere`).

    Parameters:
    x1 (float): Radial coordinate (r).
    x2, x3 (float): Angular/vertical coordinates (unused).
    stack (str): Layer identifier ('top', 'bottom', or 'uniform').

    Returns:
    float: Radial strain factor ``1 / azimuthal_grad_sphere(x1, x2, x3, stack)``.
    """
    return 1/azimuthal_grad_sphere(x1,x2,x3,stack)

def radial_grad_ellipse(x1, x2, x3, stack):
    """
    Calculate the radial gradient strain factor in elliptic coordinates (reciprocal of `azimuthal_grad_ellipse`).

    Parameters:
    x1 (float): Elliptic radial coordinate (mu).
    x2 (float): Elliptic angular coordinate (nu).
    x3 (float): Vertical coordinate (z, unused).
    stack (str): Layer identifier ('top', 'bottom', 'uniform', 'basal-top', etc.).

    Returns:
    float: Radial strain factor ``1 / azimuthal_grad_ellipse(x1, x2, x3, stack)``.
    """
    global AMP
    global NODE2S_DICT
    return 1/azimuthal_grad_ellipse(x1, x2, x3, stack)

def azimuthal_grad_ellipse(x1, x2, x3, stack):
    """
    Calculate the azimuthal gradient strain factor in elliptic coordinates using the encapsulated ellipse parameter `s`.

    Converts elliptic coordinates `(x1, x2)` to Cartesian `(x, y)` using `C[2]`, looks up the
    precomputed normalized ellipse parameter `s` in `NODE2S_DICT` (with a KDTree fallback within `1e-5`),
    and evaluates ``AMP * sqrt(1 - (s / 2)**2)`` (scaled by `TOP_DIFF` for 'top').

    Parameters:
    x1 (float): Elliptic radial coordinate (mu).
    x2 (float): Elliptic angular coordinate (nu).
    x3 (float): Vertical coordinate (z, unused).
    stack (str): Layer identifier ('top', 'bottom', 'uniform', 'basal-top', etc.).

    Returns:
    float: Azimuthal strain factor, `1.0` for `'basal-top'`, or `np.nan` if `s` is `NaN`.
    """
    global AMP
    global NODE2S_DICT
    global C

    x_cart, y_cart = TopoSPAM.elliptic2xy(x1,x2,C[2])
    if 'basal-top' in stack:
        return np.float64(1)
    try:
        s_found = NODE2S_DICT[(x_cart, y_cart)]/2
    except:
        node_points_array = np.array(list(NODE2S_DICT.keys()))
        lookup_tree = KDTree(node_points_array)
        tol = 1e-5
        distance, index = lookup_tree.query(np.array((x_cart,y_cart)), k=1, distance_upper_bound=tol)
        if distance <= tol:  # Check if a point was actually found within the tolerance
            found_key_tuple = tuple(node_points_array[index])
            s_found = NODE2S_DICT[found_key_tuple]/2
        else:
            print(f"trying kdtree with {distance}")
            print(x1, x2, C[2])
            print(x_cart, y_cart, C[2])
            raise KeyError

    if np.isnan(s_found):
        return np.nan
    if stack == 'top':
        return AMP*TOP_DIFF*(np.sqrt(1-(s_found)**2))
    elif stack == 'bottom':
        return AMP*np.sqrt(1-(s_found)**2)
    elif stack == 'uniform':
        return AMP*np.sqrt(1-(s_found)**2)
    else:
        return AMP*np.sqrt(1-(s_found)**2)
    return 1

def set_AMP(val):
    """Set the global strain amplitude `AMP`."""
    global AMP
    AMP = val

def set_A(val):
    """Set the global shape/section parameter `A`."""
    global A
    A = val

def set_R(val):
    """Set the global rescaling/radius parameter `R`."""
    global R
    R = val

def set_NODE2S_DICT(val):
    """Set the global mapping `NODE2S_DICT` from `(x, y)` coordinates to ellipse parameter `s`."""
    global NODE2S_DICT
    NODE2S_DICT = val

def set_TOP_DIFF(val):
    """Set the global top-layer differential scaling factor `TOP_DIFF`."""
    global TOP_DIFF
    TOP_DIFF = val

def set_C(val):
    """Set the global center / elliptic focus parameter `C`."""
    global C
    C = val

def set_FIXED(val):
    """Set the global `FIXED` flag."""
    global FIXED
    FIXED = val

__init_global_vars__()