import numpy as np
import os
import subprocess
import time
import vtk
import matplotlib.pyplot as plt
from vtk.util.numpy_support import vtk_to_numpy
from vtk.numpy_interface import dataset_adapter as dsa
from ipywidgets import widgets, interact_manual, FloatProgress
from matplotlib.offsetbox import AnchoredText
import linecache
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
from TopoSPAM.mesh_methods import *
global repo_path
repo_path = None

a = 1

def set_repo_path(path):
    """
    Set the repository path and check if there's a bin folder with a Makefile inside.

    Args:
    - path (str): The path to the repository.

    Returns:
    - bool: True if there's a bin folder with a makefile inside, False otherwise.
    """
    global repo_path
    # Ensure the provided path exists
    if not os.path.exists(path):
        print(f"Error: The path '{path}' does not exist.")
        return

    # Check for the bin folder
    bin_path = os.path.join(path, 'bin')
    if not os.path.exists(bin_path):
        print(f"Error: The bin folder does not exist in '{path}'.")
        return

    # Check for the Makefile inside the bin folder
    makefile_path = os.path.join(bin_path, 'makefile')
    if not os.path.exists(makefile_path):
        print(f"Error: makefile not found in the bin folder of '{path}'.")
        return

    print(f"Success: The path '{path}' contains the TopoSPAM repository.")
    repo_path = path
    return


class ActiveFluidParameters:
    Gd_Sz = 41
    Ks = 1.0
    Kb = 1.0
    dmu = 0.0
    nu = 0.0
    zeta = 1.0
    lamda = 1.0
    eta = 1.0
    gama = 1.0
    tf = 1
    dt = 1e-2
    wrat = 1
    Vtol = 1e-2
    absttol = 1e-3
    relttol = 1e-3


def RunActiveFluidSimulation(Params, nCores=1):
    global repo_path
    data = np.array([Params.Gd_Sz,
                     Params.Ks,
                     Params.Kb,
                     Params.dmu,
                     Params.nu,
                     Params.zeta,
                     Params.lamda,
                     Params.eta,
                     Params.gama,
                     Params.tf,
                     Params.dt,
                     Params.wrat,
                     Params.Vtol,
                     Params.absttol,
                     Params.relttol
                     ])
    np.savetxt(repo_path+'/bin/active2d.csv', data, delimiter=' ')
    output_dir = os.path.join(repo_path, 'bin', 'Active2dOutput')

    # Check if the directory exists
    if os.path.exists(output_dir):
        # Clear the directory
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    else:
        # Create the directory
        os.makedirs(output_dir)
    os.popen('[ -d'+repo_path+'/bin/Active2dOutput/ ] && rm -rf '+repo_path +
             '/bin/Active2dOutput/* || mkdir -p '+repo_path+'/bin/Active2dOutput/')
    cmd = [
        "/bin/bash", "-c",
        "source /usr/local/openfpm/source/openfpm_vars && mpirun -np " +
        str(nCores)+" ../Active2d ../active2d.csv"
    ]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, cwd=output_dir)
        stdout, stderr = p.communicate()
        # Check for errors
        if p.returncode != 0:
            print(f"Command failed with error code {p.returncode}")
            if stderr:
                print(f"Error message: {stderr.decode('utf-8')}")
        else:
            # Split the output into lines and print the last two lines
            output_lines = stdout.decode('utf-8').splitlines()
            print(output_lines[-2])
            print(output_lines[-1])

    except Exception as e:
        print(f"Failed to run command: {e}")
    return int(output_lines[-1].split()[-1])


def RunActiveFluidSimulationWithProgress(Params, nCores=1):
    global repo_path
    data = np.array([Params.Gd_Sz,
                     Params.Ks,
                     Params.Kb,
                     Params.dmu,
                     Params.nu,
                     Params.zeta,
                     Params.lamda,
                     Params.eta,
                     Params.gama,
                     Params.tf,
                     Params.dt,
                     Params.wrat,
                     Params.Vtol,
                     Params.absttol,
                     Params.relttol
                     ])
    np.savetxt(repo_path+'/bin/active2d.csv', data, delimiter=' ')
    output_dir = os.path.join(repo_path, 'bin', 'Active2dOutput')
    # Check if the directory exists
    if os.path.exists(output_dir):
        # Clear the directory
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
    else:
        # Create the directory
        os.makedirs(output_dir)
    p = subprocess.Popen('source  /usr/local/openfpm/source/openfpm_vars && ../Active2d ../active2d.csv',
                         stdout=subprocess.PIPE, cwd=repo_path+'/bin/Active2dOutput', shell=True)
    f = FloatProgress(value=0.0, min=0.0, max=Params.tf)  # instantiate the bar
    print("Simulation Progress (Based on current time value)")
    display(f)  # display the bar
    ctr = 0
    for line in iter(p.stdout.readline, b''):
        if (ctr > 5):
            outp = line.rstrip().decode('utf-8')
            if (outp.split()[0] == "Total" or outp.split()[0] == "The"):
                print(outp)
            else:
                f.value = float(line.rstrip().decode('utf-8'))
        ctr += 1
    print("Simulation finished (reached t="+str(Params.tf)+")")
    return int(outp.split()[-1])


def getSimData(iteration):
    global repo_path
    PropNames = ['00-Polarization', '01-Velocity', '02-Vorticity_0_0', '02-Vorticity_0_1', '02-Vorticity_1_0', '02-Vorticity_1_1', '03-ExternalForce', '04-Pressure', '05-StrainRate_0_0', '05-StrainRate_0_1', '05-StrainRate_1_0', '05-StrainRate_1_1', '06-Stress_0_0',
                 '06-Stress_0_1', '06-Stress_1_0', '06-Stress_1_1', '07-MolecularField', '08-DPOL', '09-DV', '10-VRHS', '11-f1', '12-f2', '13-f3', '14-f4', '15-f5', '16-f6', '17-V_T', '18-DIV', '19-DELMU', '20-HPB', '21-FrankEnergy', '22-R', 'SubsetNumber', 'domain']
    if not os.path.exists(repo_path+'/bin/Active2dOutput/Polar_'+str(iteration)+'.pvtp'):
        print("Iteration does not exists")
        return None
    reader = vtk.vtkXMLPPolyDataReader()
    reader.SetFileName(
        repo_path+'/bin/Active2dOutput/Polar_'+str(iteration)+'.pvtp')
    reader.Update()
    nodes = vtk_to_numpy(dsa.WrapDataObject(reader.GetOutput()).Points)
    t = float(linecache.getline(repo_path+'/bin/Active2dOutput/Polar_' +
              str(iteration)+'.pvtp', 5, module_globals=None))
    Pol = vtk_to_numpy(
        reader.GetOutput().GetPointData().GetArray(PropNames[0]))
    Vel = vtk_to_numpy(
        reader.GetOutput().GetPointData().GetArray(PropNames[1]))
    FE = vtk_to_numpy(
        reader.GetOutput().GetPointData().GetArray('21-FrankEnergy'))
    x, y = nodes[:, 0], nodes[:, 1]
    return x, y, Pol, Vel, FE, t


def VizualizeIteration(iteration=0):
    x, y, Pol, Vel, FE, t = getSimData(iteration)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    q1 = ax1.quiver(x, y, Pol[:, 0], Pol[:, 1], FE, cmap=plt.cm.jet)
    fig.colorbar(q1, cmap=plt.cm.jet, label='Frank Energy Density', ax=ax1)
    q2 = ax2.quiver(x, y, Vel[:, 0], Vel[:, 1], np.linalg.norm(
        Vel, axis=1), cmap=plt.cm.viridis)
    ax1.set_title("Polarity Vectors")
    ax2.set_title("Velocity Vectors")
    fig.colorbar(q2, cmap=plt.cm.viridis, label='Velocity Magnitude', ax=ax2)
    fig.suptitle('Time:'+str(round(t, 2)))
    # ax1.annotate('Time:'+str(round(t,2)), xy=(-0.5, 11), xycoords='data', annotation_clip=False,size=15)
    plt.show()
    return plt


def VizualizeAnimate(finalStep, jump=1):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    x, y, Pol, Vel, FE, t = getSimData(finalStep)
    q1 = ax1.quiver(x, y, Pol[:, 0], Pol[:, 1], FE,
                    cmap=plt.cm.jet, width=0.005, headlength=4)
    q2 = ax2.quiver(x, y, Vel[:, 0], Vel[:, 1], np.linalg.norm(
        Vel, axis=1), cmap=plt.cm.viridis, width=0.005, headlength=4)
    ax1.set_title("Polarity Vectors")
    ax2.set_title("Velocity Vectors")
    c1 = fig.colorbar(q1, cmap=plt.cm.jet,
                      label='Frank Energy Density', ax=ax1)
    c2 = fig.colorbar(q2, cmap=plt.cm.viridis,
                      label='Velocity Magnitude', ax=ax2)
    tittle = fig.suptitle("Time:"+str(round(t, 2)))
    # anno=ax1.annotate('Time:'+str(t), xy=(-0.5, 10), xycoords='data', annotation_clip=False,size=15)

    def animate(i):
        x, y, Pol, Vel, FE, t = getSimData(i)
        q1.set_UVC(Pol[:, 0], Pol[:, 1], FE)
        q2.set_UVC(Vel[:, 0], Vel[:, 1], np.linalg.norm(Vel, axis=1))
        tittle.set_text("Time:"+str(round(t, 2)))
    anim = FuncAnimation(fig, animate, np.arange(
        1, finalStep, jump), interval=150)
    display(HTML(anim.to_html5_video()))
    plt.close()


class SpringLatticeParameters:

    thickness = 1.0
    lambda_tensor_diagonal = [1.5, 1/1.5, 1]
    nematic_coordinates = "polar"
    mesh_geometry = "circle"


def load_mesh(Params, thick_mesh_file=None):  # find a better way to refer to the mesh file
    """
    Load a pickled 3D spring-lattice mesh (`[balls_df, springs_df]`) into `Params`.

    Parameters:
    Params (SpringLatticeParameters): Parameter object specifying `mesh_geometry`
        (`'square'` or `'circle'`).
    thick_mesh_file (str, optional): Path to a `.pkl` mesh file. If `None`, loads the
        default mesh for `Params.mesh_geometry` from `repo_path`.

    Returns:
    SpringLatticeParameters: Updated `Params` with `balls`, `springs`, and `init_positions`.
    """

    global repo_path

    if Params.mesh_geometry == "square":
        if thick_mesh_file is None:
            thick_mesh_file = os.path.join(
                repo_path, "src/TopoSPAM/meshes/square.pkl")
        # replace the line below to either create a mesh or read a mesh
        [balls_df, springs_df] = pickle.load(open(thick_mesh_file, 'rb'))
        # setting thickness
        #balls_df["z"][len(balls_df)//2:] = Params.thickness
        # offsetting the mesh so that it starts from y = 0
        balls_df["y"] = balls_df["y"] - balls_df["y"].min()
        # update springs
        springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']])

    elif Params.mesh_geometry == "circle":
        if thick_mesh_file is None:
            thick_mesh_file = os.path.join(
                repo_path, "src/TopoSPAM/meshes/circle.pkl")
        [balls_df, springs_df] = pickle.load(open(thick_mesh_file, 'rb'))
        # setting thickness
        #balls_df["z"][len(balls_df)//2:] = Params.thickness
        # if any of the balls have x = 0 then offset by small amount
        ind = balls_df[balls_df["x"] == 0].index
        balls_df.loc[ind, "x"] = 0.00001
        # update springs
        springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']])
        # compute the polar coordinates of the balls
        center_co = np.mean(balls_df[["x", "y", "z"]].values,axis = 0)
        balls_df["r"] = np.sqrt((balls_df["x"]-center_co[0])**2 + (balls_df["y"]-center_co[1])**2)
        balls_df["theta"] = np.arctan2(balls_df["y"]-center_co[1], balls_df["x"]-center_co[0])

    # springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']]) #, compute_lo = True
    Params.balls = balls_df
    Params.springs = springs_df
    Params.init_positions = balls_df[["x", "y", "z"]]

    return (Params)

def set_current_positions(Params):
    """Store the current `Params.balls[['x', 'y', 'z']]` coordinates in `Params.current_positions`."""
    Params.current_positions = Params.balls[["x","y","z"]]

def load_strain_pattern(Params, use_init = False, center_co = None, ellipse_foci = None):
    """
    Compute and assign spring rest lengths (`l0`) from `Params.lambda_tensor_diagonal`.

    Parameters:
    Params (SpringLatticeParameters): Lattice parameters object containing `balls`, `springs`,
        `lambda_tensor_diagonal`, `nematic_coordinates`, and optional ellipse parameters
        (`c0`, `ef`, `s_dict`, `s_thresh`, `L`).
    use_init (bool, optional): If `True`, compute rest lengths from `Params.init_positions`
        rather than current `Params.balls` positions. Defaults to `False`.
    center_co (array-like, optional): `(x, y, z)` center offset; defaults to mean ball position.
    ellipse_foci (float, optional): Half-focal distance for `'elliptic'` coordinates; computed
        automatically if `None`.

    Returns:
    SpringLatticeParameters: Updated `Params` with new `springs['l0']`.
    """

    balls_df = Params.balls
    springs_df = Params.springs
    lambda_tensor_diagonal = Params.lambda_tensor_diagonal
    nematic_coordinates = Params.nematic_coordinates
    # compute the rest length of each spring
    if center_co is None:
        center_co = np.mean(balls_df[["x", "y", "z"]].values,axis = 0)
    #print(center_co)
    if nematic_coordinates == 'elliptic' and ellipse_foci is None: 
        ellipse_foci = get_ellipse_foci(Params)

    c0_val = Params.c0 if hasattr(Params, 'c0') else None
    ef_val = Params.ef if hasattr(Params, 'ef') else None
    s_vals_map = Params.s_dict if hasattr(Params, 's_dict') else None
    L = Params.L if hasattr(Params, 'L') else None
    if nematic_coordinates=='sc_ellipse' and s_vals_map is None:
        print(f"Warning: s_vals_map is not defined!")
    s_thresh = Params.s_thresh if hasattr(Params, 's_thresh') else 1e-6

    if use_init:
        springs_df['l0'] = springs_df.apply(get_rest_length, axis=1, lambda_tensor_diagonal=lambda_tensor_diagonal,
                                            nematic_coordinates=nematic_coordinates, balls_df=balls_df, center_co=center_co,
                                            init_pos = Params.init_positions, ellipse_foci = ellipse_foci,
                                            c0_param=c0_val, ef_param=ef_val,s_vals_map=s_vals_map, s_thresh=s_thresh,L = L)
    else:
        springs_df['l0'] = springs_df.apply(get_rest_length, axis=1, lambda_tensor_diagonal=lambda_tensor_diagonal,
                                            nematic_coordinates=nematic_coordinates, balls_df=balls_df, center_co=center_co,
                                            init_pos = None, ellipse_foci = ellipse_foci,
                                            c0_param=c0_val, ef_param=ef_val,s_vals_map=s_vals_map, s_thresh=s_thresh,L = L)
    springs_df['l0_target'] = springs_df['l0']
    springs_df['l1_initial'] = springs_df['l1']
    Params.springs = springs_df

    return (Params)


def get_lambda_tensor(pos_vector, lambda_tensor_diagonal, nematic_coordinates="polar",
                      center = [0,0,0], ellipse_foci = 0,
                      s_val_param = None, c0_param = None,ef_param = None, s_thresh = None, L = None):
    """
    This function computes the director field for a given point in space
    and the magnitude of the lambda coefficient at that point
    and it returns the lambda tensor at that point in cartesian coordinates
    This can be made more general by allowing the user to input the director field
    """

    [lambda1, lambda2, lambda3] = lambda_tensor_diagonal
    ball_stack = pos_vector[3]
    if nematic_coordinates == "polar":
        pos_vector[0] -= center[0]
        pos_vector[1] -= center[1]
        pos_vector[2] -= center[2]
        theta = np.arctan2(pos_vector[1], pos_vector[0])
        r = np.sqrt((pos_vector[0])**2 + (pos_vector[1])**2)
        z = pos_vector[2]
        director1 = np.array([pos_vector[0]/r, pos_vector[1]/r, 0])
        director2 = np.array([-pos_vector[1]/r, pos_vector[0]/r, 0])
        director3 = np.array([0, 0, 1])
        lambda_tensor = lambda1(r, theta, z, ball_stack)*np.tensordot(director1, director1, axes=0) \
            + lambda2(r, theta, z, ball_stack)*np.tensordot(director2, director2, axes=0) \
            + lambda3(r, theta, z, ball_stack)*np.tensordot(director3, director3, axes=0)

    elif nematic_coordinates == "cartesian":
        try:
            pos_vector[0] -= center[0]
            pos_vector[1] -= center[1]
            pos_vector[2] -= center[2]
            director1 = [1, 0, 0]
            director2 = [0, 1, 0]
            director3 = [0, 0, 1]
            [x, y, z] = pos_vector[:3]
            lambda_tensor = lambda1(x, y, z, ball_stack)*np.tensordot(director1, director1, axes=0) \
                + lambda2(x, y, z, ball_stack)*np.tensordot(director2, director2, axes=0) \
                + lambda3(x, y, z, ball_stack)*np.tensordot(director3, director3, axes=0)
        except:
            return [x,y,z,ball_stack]

    elif nematic_coordinates == "elliptic":
        pos_vector[0] -= center[0]
        pos_vector[1] -= center[1]
        pos_vector[2] -= center[2]
        c = ellipse_foci
        mu, nu = xy2elliptic(pos_vector[0],pos_vector[1],c)
        z = pos_vector[2]
        # Calculate the normalization factor for the elliptical coordinates
        norm = np.sqrt((np.cosh(mu)*np.sin(nu))**2+(np.sinh(mu)*np.cos(nu))**2)
        
        # Calculate the director vectors in elliptical coordinates
        director1 = np.array([np.sinh(mu) * np.cos(nu), np.cosh(mu) * np.sin(nu), 0]/norm)
        director2 = np.array([-np.cosh(mu) * np.sin(nu), np.sinh(mu) * np.cos(nu), 0]/norm)
        director3 = np.array([0, 0, 1])
        lambda_tensor = lambda1(mu, nu, z, ball_stack)*np.tensordot(director1, director1, axes=0) \
            + lambda2(mu, nu, z, ball_stack)*np.tensordot(director2, director2, axes=0) \
            + lambda3(mu, nu, z, ball_stack)*np.tensordot(director3, director3, axes=0)

    elif nematic_coordinates == "shifted_circ":
        pos_vector[0] -= center[0]
        pos_vector[1] -= center[1]
        pos_vector[2] -= center[2]
        x = pos_vector[0]
        y = pos_vector[1]+L
        z = pos_vector[2]

        phi = np.arccos(1-y/L)
        e_cos = np.cos(phi)
        e_sin = np.sin(phi)

        director1 = np.array([-e_sin, e_cos, 0])
        director2 = np.array([e_cos, e_sin, 0])
        director3 = np.array([0, 0, 1])
        lambda_tensor = lambda1(x, y, z, ball_stack) * np.tensordot(director1, director1, axes=0) \
                        + lambda2(x, y, z, ball_stack) * np.tensordot(director2, director2, axes=0) \
                        + lambda3(x, y, z, ball_stack) * np.tensordot(director3, director3, axes=0)

    elif nematic_coordinates == "sc_ellipse":
        pos_vector[0] -= center[0]
        pos_vector[1] -= center[1]
        pos_vector[2] -= center[2]
        [x, y, z] = pos_vector[:3]
        s_val = s_val_param
        c0 = c0_param
        ef = ef_param
        if s_val is None or c0 is None or ef is None:
            if s_val is None:
                print(f"s_val is None on position {[x,y,z]}")
            raise ValueError("s_val_param, c0_param, or ef_param is None for semi_confocal_elliptic calculation. "
                             "Ensure these are correctly provided via Params.s_dict, Params.c0, Params.ef.")

        if s_val<=s_thresh:
            s_val = s_thresh
        A_squared_denom = (c0 / ef) ** 2 * s_val ** (2 * ef)
        term1 = s_val ** (2 * (ef - 1)) / (ef ** 2)
        term2 = 1.0
        B_squared_denom = (c0 ** 2) * (s_val ** 2) * (term1 - term2)

        X_c_s = c0 * (1 - s_val)
        X_shifted_for_ellipse_eq = x - X_c_s
        Nx_unnormalized = X_shifted_for_ellipse_eq / A_squared_denom
        Ny_unnormalized = y / B_squared_denom
        norm = np.sqrt(Nx_unnormalized ** 2 + Ny_unnormalized ** 2)

        director1 = np.array([Nx_unnormalized / norm, Ny_unnormalized / norm, 0.0])
        director2 = np.array([-Ny_unnormalized / norm, Nx_unnormalized / norm, 0.0])
        director3 = np.array([0.0, 0.0, 1.0])

        lambda_tensor = lambda1(x, y, z, ball_stack) * np.tensordot(director1, director1,axes=0) \
                        + lambda2(x, y, z, ball_stack) * np.tensordot(director2,director2, axes=0) \
                        + lambda3(x, y, z, ball_stack) * np.tensordot(director3,director3, axes=0)

    elif nematic_coordinates == "sc_ellipse_r":
        pos_vector[0] -= center[0]
        pos_vector[1] -= center[1]
        pos_vector[2] -= center[2]
        [x, y, z] = pos_vector[:3]
        s_val = s_val_param
        c0 = c0_param
        ef = ef_param
        R = s_thresh
        if s_val is None or c0 is None or ef is None:
            raise ValueError("s_val_param, c0_param, or ef_param is None for semi_confocal_elliptic calculation. "
                             "Ensure these are correctly provided via Params.s_dict, Params.c0, Params.ef.")
        M = c0/ef-R
        A_squared_denom = (M*s_val+R)**2
        B_squared_denom = A_squared_denom-(c0 ** 2) * (s_val ** 2)

        X_c_s = c0 * (1 - s_val)
        X_shifted_for_ellipse_eq = x - X_c_s
        Nx_unnormalized = X_shifted_for_ellipse_eq / A_squared_denom
        Ny_unnormalized = y / B_squared_denom
        norm = np.sqrt(Nx_unnormalized ** 2 + Ny_unnormalized ** 2)

        director1 = np.array([Nx_unnormalized / norm, Ny_unnormalized / norm, 0.0])
        director2 = np.array([-Ny_unnormalized / norm, Nx_unnormalized / norm, 0.0])
        director3 = np.array([0.0, 0.0, 1.0])

        lambda_tensor = lambda1(x, y, z, ball_stack) * np.tensordot(director1, director1, axes=0) \
                        + lambda2(x, y, z, ball_stack) * np.tensordot(director2, director2, axes=0) \
                        + lambda3(x, y, z, ball_stack) * np.tensordot(director3, director3, axes=0)
    else:
        raise ValueError(f"Unknown nematic_coordinates type: {nematic_coordinates}")
    return (lambda_tensor)


def get_rest_length(row, lambda_tensor_diagonal=None, nematic_coordinates="polar", balls_df=None,
                    center_co=[0,0,0], init_pos = None, ellipse_foci = 0,
                    c0_param=None, ef_param=None, s_vals_map=None, s_thresh = None, L = None):
    # this function will take a row of the springs_df and return the rest length

    # get lambda tensor at one endpoint in cartesian coordinates
    if balls_df is None:
        raise NameError('Please provide balls_df to this function')
    if init_pos is not None:
        ball1 = pd.concat([init_pos.iloc[row['ball1']],balls_df.iloc[row["ball1"]][["stack"]]]).values
        ball2 = pd.concat([init_pos.iloc[row['ball2']],balls_df.iloc[row["ball2"]][["stack"]]]).values
    else:
        ball1 = balls_df.iloc[row["ball1"]][["x", "y", "z","stack"]].values
        ball2 = balls_df.iloc[row["ball2"]][["x", "y", "z","stack"]].values
        # Retrieve specific s_val for each ball from the s_vals_map
    if s_vals_map is None:
        s_val_ball1 = None
        s_val_ball2 = None
    else:
        x1 = ball1[0]-center_co[0]
        y1 = ball1[1]-center_co[1]
        x2 = ball2[0]-center_co[0]
        y2 = ball2[1]-center_co[1]
        s_val_ball1 = s_vals_map[(x1,y1)]
        s_val_ball2 = s_vals_map[(x2,y2)]


    lambda_alpha = get_lambda_tensor(
        ball1, lambda_tensor_diagonal,
        nematic_coordinates=nematic_coordinates, center = center_co, ellipse_foci = ellipse_foci,
        s_val_param=s_val_ball1, c0_param=c0_param, ef_param=ef_param, s_thresh=s_thresh, L=L
    )

    # get lambda tensor at other endpoint
    lambda_beta = get_lambda_tensor(
        ball2, lambda_tensor_diagonal,
        nematic_coordinates=nematic_coordinates, center = center_co, ellipse_foci = ellipse_foci,
        s_val_param=s_val_ball2, c0_param=c0_param, ef_param=ef_param, s_thresh=s_thresh, L=L)
    # average the lambda tensors
    try:
        lambda_avg = (lambda_alpha + lambda_beta)/2
    except:
        print("Crashed on:")
        print(f'labmdas:{lambda_alpha, lambda_beta} with types: {type(lambda_alpha), type(lambda_beta)}')
        print(f'balls where:{ball1, ball2}')
        raise ValueError
    # Multiply the average lambda tensor with the original spring vector
    # get the rest length by taking the norm of the above vector
    spring_vector = np.array(
        [row['x1'] - row['x2'], row['y1'] - row['y2'], row['z1'] - row['z2']])
    new_rest_length = np.linalg.norm(
        np.matmul(lambda_avg, spring_vector))

    return (new_rest_length)


def add_noise(Params, noise=0.1, mode = '3d', noise_type = 'norm'):
    """
    Add random coordinate perturbations to `Params.balls` and update spring lengths.

    Parameters:
    Params (SpringLatticeParameters): Lattice parameters object.
    noise (float, optional): Noise amplitude/scale. Defaults to `0.1`.
    mode (str, optional): Axes to perturb (`'3d'`, `'xy'`, `'xz'`, `'yz'`, `'x'`, `'y'`, `'z'`). Defaults to `'3d'`.
    noise_type (str, optional): Distribution (`'norm'`, `'abs'`, `'uniform'`). Defaults to `'norm'`.

    Returns:
    SpringLatticeParameters: Updated `Params`.
    """
    if noise_type == 'norm':
        rand_noise = noise * np.random.randn(*Params.balls[["x", "y", "z"]].shape)
    elif noise_type == 'abs':
        rand_noise = np.abs(noise*np.random.randn(*Params.balls[["x", "y", "z"]].shape))
    elif noise_type == 'uniform':
        rand_noise = noise * np.random.uniform(*Params.balls[["x", "y", "z"]].shape)
    if mode == '3d':
        Params.balls[["x", "y", "z"]] = Params.balls[["x", "y", "z"]] + \
            rand_noise
    elif mode == 'xy':
        Params.balls[["x", "y"]] = Params.balls[["x", "y"]] + \
                                        rand_noise[:,[0,1]]
    elif mode == 'xz':
        Params.balls[["x","z"]] =  Params.balls[["x", "z"]] + \
                                        rand_noise[:,[0,2]]
    elif mode == 'yz':
        Params.balls[["y", "z"]] = Params.balls[["y", "z"]] + \
                                   rand_noise[:,[1,2]]
    elif mode == 'x':
        Params.balls['x']=Params.balls["x"] + \
                                   rand_noise[:,0]
    elif mode == 'y':
        Params.balls['y'] = Params.balls["y"] + \
                            rand_noise[:, 1]
    elif mode == 'z':
        Params.balls['z'] = Params.balls["z"] + \
                            rand_noise[:, 2]
    Params.springs = update_springs(
        Params.springs, Params.balls[['x', 'y', 'z']])
    return Params


def visualize(Params, ax=None, fig=None, mode="discrete", x='x', y='y',
              title="Strain Pattern", color_min=0.7, color_max=1.3, state="final",
              tick_fontsize=10, label_fontsize=16, cbar_name=r'$\frac{l_{rest}}{l_{init}}$', title_fontsize=20,
              xlim_min=-1.2, xlim_max=1.2, ylim_min=-1.2, ylim_max=1.2, plot_only_top=True, plot_stack = None, line_color_values = None, show_cbar = True,
              line_color = "gray", label = '', col_map = 'managua',lw = 1.5):
    """
    Visualize the spring lattice in its initial, current, or final state.

    Parameters:
    Params (SpringLatticeParameters): Lattice parameters object.
    ax (matplotlib.axes.Axes, optional): Target axes; creates a new figure if `None`.
    fig (matplotlib.figure.Figure, optional): Target figure.
    mode (str, optional): Visualization mode (`'discrete'` or `'continuous'`). Defaults to `'discrete'`.
    x, y (str, optional): Coordinate columns to plot on horizontal/vertical axes. Defaults to `'x'`, `'y'`.
    title (str, optional): Plot title. Defaults to `'Strain Pattern'`.
    color_min, color_max (float, optional): Colorbar limits.
    state (str, optional): Lattice state to plot (`'initial'`, `'final'`, or `'current'`). Defaults to `'final'`.
    plot_only_top (bool, optional): Whether to plot only the top stack (unless `plot_stack` is set).
    plot_stack (str, optional): Specific stack layer to plot (e.g., `'top'`, `'bottom'`).
    line_color_values (array-like, optional): Custom per-spring values for coloring.
    show_cbar (bool, optional): Whether to display the colorbar. Defaults to `True`.
    line_color (str, optional): Fallback/edge color. Defaults to `'gray'`.
    label (str, optional): Collection label for legends.
    col_map (str, optional): Matplotlib colormap name. Defaults to `'managua'`.
    lw (float, optional): Line width for springs. Defaults to `1.5`.

    Returns:
    tuple: `(fig, ax)` Matplotlib figure and axes.
    """

    if mode == "continuous":
        pass

    elif mode == "discrete":

        balls_df = Params.balls
        springs_df = Params.springs

        if state == "initial":
            balls_df[['x', 'y', 'z']] = Params.init_positions.values
        elif state == "final":
            balls_df[['x', 'y', 'z']] = Params.final_positions.values
        elif state == "current":
            balls_df[['x', 'y', 'z']] = Params.current_positions.values
        springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']])

        if ax is None:
            fig, ax = plt.subplots()

        fig, ax = plot_shell_on_given_ax(balls_df, springs_df, x=x, y=y, ax=ax, fig=fig,
                                         xlim_min=xlim_min, xlim_max=xlim_max, ylim_min=ylim_min, ylim_max=ylim_max,
                                         title=title, color_min=color_min, color_max=color_max, cmap=col_map, return_ax=True,
                                         show_cbar=show_cbar, tick_fontsize=tick_fontsize, cbar_name=cbar_name, label_fontsize=label_fontsize,
                                         plot_only_top=plot_only_top, plot_stack = plot_stack, line_color_values = line_color_values, line_color = line_color,collection_label = label, linewidth = lw,
                                         )
        # title
        ax.set_title(title, fontsize=title_fontsize)
        return fig, ax

    # return ax


def VisualizeAnimate(params, axes=['x', 'z'], dirname = None):
    """
    Create a Matplotlib animation of the spring lattice from C++ simulation CSV snapshots.

    Parameters:
    params (SpringLatticeParameters): Lattice parameters object.
    axes (list of str, optional): Two coordinate axes to project onto. Defaults to `['x', 'z']`.
    dirname (str, optional): Directory containing `Spring_0_*.csv` output files.
    """
    # get all csv starting with pattern Spring_0_*.csv
    if dirname is None:
        dirname = params.repo_path + '/bin/SpringLatticeOutput/files/'
    file_list = glob.glob(dirname + 'Spring_0_*.csv')
    file_list = np.sort(file_list)
    print(f'Found {len(file_list)} in Output folder')
    # extract timepoints from filenames using pattern Spring_0_<timepoint>.csv
    timepoints = np.array(
        [int(os.path.basename(f).replace('Spring_0_', '').replace('.csv', '')) for f in file_list])

    fig, ax = plt.subplots(figsize=(8, 8))

    # --- Initial Plot Setup ---
    # This part sets up the plot for the first frame and creates all the artists
    # We save references to the artists (LineCollection, title) to update them later

    balls_df = params.balls
    springs_df = params.springs
    balls_df[['x', 'y', 'z']] = params.init_positions.values
    springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']])

    # Use a fixed colormap range for consistency
    color_min, color_max = 0.5  , 1.5

    # Create the initial LineCollection artist
    x, y = axes
    points_1 = np.array(springs_df[[x + '1', y + '1']]).reshape(-1, 1, 2)
    points_2 = np.array(springs_df[[x + '2', y + '2']]).reshape(-1, 1, 2)
    segments = np.concatenate([points_1, points_2], axis=1)
    line_color_values = np.array(springs_df['l0_target'] / springs_df['l1_initial'])

    all_x = np.concatenate([springs_df[x + '1'], springs_df[x + '2']])
    all_y = np.concatenate([springs_df[y + '1'], springs_df[y + '2']])

    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()

    # Add a buffer to the limits
    x_buffer = (x_max - x_min) * 0.1
    y_buffer = (y_max - y_min) * 0.1
    ax.set_xlim(x_min - x_buffer, x_max + x_buffer)
    ax.set_ylim(y_min - y_buffer, y_max + y_buffer)

    norm = plt.Normalize(color_min, color_max)
    lc = LineCollection(segments, cmap="RdBu_r", norm=norm)
    lc.set_array(line_color_values)
    ax.add_collection(lc)

    # Set plot limits and aspect
    ax.set_aspect('equal')

    # Create the colorbar once
    cbar_name = r'$\frac{l_{rest}}{l_{init}}$'
    cbar = fig.colorbar(lc, ax=ax, ticks=[color_min, color_max])
    cbar.ax.set_yticklabels(labels=[str(round(color_min, 2)), str(round(color_max, 2))], fontsize=10)
    cbar.ax.set_ylabel(cbar_name, rotation=0, fontsize=16)

    # Set the main title
    ax.set_title("Strain Pattern", fontsize=20)
    # Create a separate title object to update in the animation
    time_title = fig.suptitle("Time: 0.00", fontsize=20)

    # --- Animation Function ---
    # This function only updates the data of the existing artists
    def animate(i):
        # Read the new data for this timepoint
        springs_df_temp = pd.read_csv(dirname + f'Spring_0_{i}.csv')

        # Update the ball positions from the springs_df
        balls_df[['x', 'y', 'z']] = springs_df_temp[['x[0]', 'x[1]', 'x[2]']].values

        # Now, update the spring lengths based on the new ball positions
        updated_springs_df = update_springs(springs_df, balls_df[['x', 'y', 'z']])

        # Recalculate the line segments and color values
        new_line_color_values = np.array(updated_springs_df['l0_target'] / updated_springs_df['l1_initial'])

        points_1 = np.array(updated_springs_df[[x + '1', y + '1']]).reshape(-1, 1, 2)
        points_2 = np.array(updated_springs_df[[x + '2', y + '2']]).reshape(-1, 1, 2)
        new_segments = np.concatenate([points_1, points_2], axis=1)

        # Update the existing LineCollection artist with the new data
        lc.set_array(new_line_color_values)
        lc.set_segments(new_segments)

        # Update the figure title
        time_title.set_text(f"Time: {i}")

        # Return the artist(s) that were modified for blitting
        return [lc, time_title]

    anim = FuncAnimation(fig, animate, frames=timepoints, interval=150, blit=True)

    display(HTML(anim.to_html5_video()))
    plt.close(fig)

def RunSpringLatticeSimulation(Params, dt=0.01, tol=1e-6, csv_t_save=500, subfolder=""):
    """
    Compile/run the C++ OpenFPM `SpringLattice` solver and load relaxed final positions.

    Parameters:
    Params (SpringLatticeParameters): Lattice parameters object with `balls` and `springs`.
    dt (float, optional): Simulation time step. Defaults to `0.01`.
    tol (float, optional): Force/energy convergence tolerance. Defaults to `1e-6`.
    csv_t_save (int, optional): Step interval for saving CSV snapshots. Defaults to `500`.
    subfolder (str, optional): Subdirectory under `runfiles/` and `sim_output/`.

    Returns:
    SpringLatticeParameters: Updated `Params` with `final_positions`, `balls`, and `springs`.
    """
    global repo_path
    dirname = repo_path+'/bin/SpringLatticeOutput/'
    bin_dir = repo_path+'/bin/'

    os.makedirs(dirname, exist_ok=True)
    os.makedirs(os.path.join(dirname, 'runfiles', subfolder), exist_ok=True)
    os.makedirs(os.path.join(dirname, 'sim_output', subfolder), exist_ok=True)

    [balls_df, springs_df] = initialize_cpp_simulation(
        Params.balls, Params.springs, dt=dt, csv_t_save=csv_t_save, tol=tol, path=dirname)

    # filelist = ['Makefile', 'SpringLattice.cpp']
    # for file in filelist:
    #    shutil.copy(bin_dir + file, dirname)

    # running the simulation
    print('$$$$$$$ Running openfpm $$$$$$$')
    os.system("cd " + bin_dir +
             # " && source /usr/local/openfpm/source/openfpm_vars " +
               "&& make SpringLattice")
    os.system("cd " + dirname +
              #" && source /usr/local/openfpm/source/openfpm_vars " + 
              "&& ../SpringLattice")
    print('$$$$ Exit OpenFPM $$$$')

    # access the output files
    final_balls_df = pd.read_csv(dirname + 'files/final_0_0.csv')
    Params.final_positions = pd.DataFrame(
        final_balls_df[['x[0]', 'x[1]', 'x[2]']].values, columns=['x', 'y', 'z'])
    Params.balls[['x', 'y', 'z']] = Params.final_positions
    Params.springs = update_springs(
        Params.springs, Params.balls[['x', 'y', 'z']])

    return (Params)
