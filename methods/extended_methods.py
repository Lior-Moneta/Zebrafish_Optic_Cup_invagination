# imports
import glob
import math
import matplotlib.cm as cm
import matplotlib.colors as colors
import os
import numpy as np
import networkx as nx
import pandas as pd
from scipy.spatial import KDTree
from scipy.spatial import distance
import TopoSPAM as TopoSPAM
import TopoSPAM.mesh_methods as topo_mm
from pyntcloud.io import ply
from scipy.linalg import svd
import time
from sklearn.decomposition import PCA
import strain_patterns as stp

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import alphashape
from shapely.geometry import Polygon, MultiPolygon, LineString, Point

import plotly.io as pio
pio.renderers.default='notebook'


# Global consts
BALLS_COLUMNS = ['ID','x','y','z','neighbours','stack',
                'mass','r','e_h_x','e_h_y','e_h_z',
                'e_R_x','e_R_y','e_R_z','e_phi_x',
                'e_phi_y','e_phi_z','pathlength','pathlength_scaled']
SPRINGS_COLUMNS = ['ID','x1','y1','z1','x2','y2','z2',
                   'k','l0','l1','dl','ball1','ball2', 
                   'type', 'viscoelastic_coeff']

# Functions
def __shift_neighbours__(neighbours, shift):
    """Return a list of neighbor indices offset by `shift`."""
    return [n + shift for n in neighbours]

def calc_lattice_center(G):
    """
    Calculate the center of a lattice graph.

    This function takes a NetworkX graph object with node attributes 'pos' representing positions.
    It calculates the center of the lattice by finding the midpoints of the range of x and y coordinates.

    Parameters:
    G (networkx.classes.graph.Graph): A NetworkX graph object. Each node has an attribute 'pos' that is a tuple representing the (x, y) position of the node.

    Returns:
    tuple: A tuple (x_cent, y_cent) representing the coordinates of the center of the lattice.
    """
    pos = nx.get_node_attributes(G,'pos')
    x_cent,y_cent = np.mean(np.array(list(pos.values())),axis = 0)
    return (x_cent,y_cent)


def calc_edge_length(G, vertex=None, length_dict=None):
    """
    Calculates the length of edges in a NetworkX graph, optionally for a specific vertex.
    
    Args:
      G (nx.Graph): A NetworkX graph object. The graph must have node positions
          stored as attributes with the key 'pos'. These positions can be
          iterables (e.g., lists, tuples) representing coordinates.
      vertex (object, optional): A vertex in the graph. If provided, calculates
          edge lengths only for edges connected to this vertex. Defaults to None,
          in which case lengths for all edges are calculated.
      length_dict (dict, optional): A pre-computed dictionary containing edge lengths
          as key-value pairs. If provided, only edge lengths connected to the
          specified vertex (if any) are recalculated and updated in the dictionary.
          Defaults to None.
    
    Returns:
      dict: A dictionary where keys are tuples representing edges (source, target nodes)
          and values are the corresponding edge lengths.
    
    Raises:
      NetworkXError: If the graph does not have node positions with the key 'pos'.
    """
    
    if not nx.get_node_attributes(G, 'pos'):
        raise nx.NetworkXError("Graph does not have node positions with key 'pos'")
    
    node_pos = nx.get_node_attributes(G, 'pos')
    edges = G.edges if vertex is None else G.edges(vertex)  # Filter edges connected to vertex
    
    if length_dict is None:
        length_dict = {}
    
    for e in edges:
        length_dict[e] = np.linalg.norm(np.array(node_pos[e[0]]) - np.array(node_pos[e[1]]))
    
    return length_dict

def get_ellipse_eccentricity(Params):
    """
    Calculate the eccentricity of the mesh's bounding ellipse in the x-y plane.

    Assumes the major semi-axis `a` lies along the x-axis (`a >= b`).

    Parameters:
    Params (SpringLatticeParameters): Lattice object containing a `balls` DataFrame with `'x'` and `'y'` columns.

    Returns:
    float: Eccentricity ``sqrt(1 - b**2 / a**2)``.

    Raises:
    ValueError: If the y-span exceeds the x-span (`a < b`).
    """
    ys = Params.balls['y']
    xs = Params.balls['x']
    a = (np.max(xs) - np.min(xs)) / 2
    b = (np.max(ys) - np.min(ys)) / 2
    if a >= b:
        e = np.sqrt(1 - b ** 2/a ** 2)
    else:
        raise ValueError("Please rotate your mesh so that the long axis is parallel the x axis")
    return e

def get_ellipse_foci(Params):
    """
    Function to calculate the distance of the foci of an ellipse from its center, given its axes.
    
    Args:
        Params (dict): A TopoSPAM DataFrame with ball coordinates 'x' and 'y' from which
                       the lengths of semi-major (a) and semi-minor (b) axes are calculated.
                       These are assumed to represent an ellipse.
                       
    Returns:
        float: Distance of each focus from the center of the ellipse. 
    
    Raises:
        ValueError: If semi-minor axis (b) is larger than the semi-major axis (a),
                    suggesting a need for rotation of the coordinate mesh.
    """
    ys = Params.balls['y']
    xs = Params.balls['x']
    a = (np.max(xs)-np.min(xs))/2
    b = (np.max(ys)-np.min(ys))/2
    if a>=b:
        c = np.sqrt(a**2-b**2)
    else:
        raise ValueError("Please rotate your mesh so that the long axis is parallel the x axis")
    return c
    
def choose_random_nodes(G, size = None):
    """
    Selects a random subset of nodes from a networkx graph.
    
    This function selects a random subset of nodes from a networkx graph. The size of the subset is 
    either specified by the user or randomly chosen between 1 and the total number of nodes in the graph.
    
    Args:
        G (networkx.Graph): The input graph.
        size (int, optional): The number of nodes to select. If None, a random number is chosen. Defaults to None.
    
    Returns:
        list: A list of nodes randomly selected from the graph.
    """
    pos = nx.get_node_attributes(G,'pos')
    if size is None:
        size = np.random.randint(1, len(pos))
    pos_list = list(pos)
    rand_ind = np.random.choice(range(len(pos_list)),size)
    nodes = [pos_list[i] for i in rand_ind]
    return nodes
    
    

def connect_graphs(G1, G2, mode='vertical', d=None, nodes=None):
    """
    Connects nodes from two graphs based on a specified mode.
    
    This function connects nodes from two input graphs (G1 and G2) based on a specified mode 
    ('vertical' or 'distance'). If the mode is 'vertical', it connects nodes that exist in both 
    graphs. If the mode is 'distance', it connects nodes from G1 to nodes from G2 if their 
    Euclidean distance is less than a specified threshold (d). The function returns a new graph 
    (G3) that contains these connections.
    
    Args:
        G1 (networkx.Graph): The first input graph.
        G2 (networkx.Graph): The second input graph.
        mode (str, optional): The mode of connection ('vertical' or 'distance'). Defaults to 'vertical'.
        d (float, optional): The distance threshold for connecting nodes in 'distance' mode. Defaults to None.
        nodes (list or int, optional): The nodes from G1 to connect. If None, a random node is chosen. 
            If an integer, that many random nodes are chosen. Defaults to None.
    
    Returns:
        networkx.Graph: A new graph that contains the connections between nodes from G1 and G2.
    """
    pos1 = nx.get_node_attributes(G1, 'pos')
    pos2 = nx.get_node_attributes(G2, 'pos')
    G3 = nx.Graph()
    pos3 = {}
    i = 0
    if nodes is None:  # if no nodes are provided, select a random node
        nodes = choose_random_nodes(G1)
    elif isinstance(nodes, int):
        nodes = choose_random_nodes(G1, size = nodes)
    for node1 in nodes:
        if node1 in G1.nodes:
            if mode == 'vertical':
                if node1 in G2.nodes:
                    G3.add_edge(2*i, 2*i+1)
                    pos3[2*i] = pos1[node1]
                    pos3[2*i+1] = pos2[node1]
                    i += 1
            elif mode == 'distance':
                for node2 in G2.nodes:
                    if distance.euclidean(pos1[node1], pos2[node2]) < d:
                        G3.add_edge(2*i, 2*i+1)
                        pos3[2*i] = pos1[node1]
                        pos3[2*i+1] = pos2[node2]
                        i += 1
    nx.set_node_attributes(G3, pos3, 'pos')
    return G3

def add_graph_to_plot(G, fig, node_color = None, edge_color = 'grey', node_size = 3, node_opacity = 0):
    """
    Add a graph to a 3D Plotly figure.

    This function takes a NetworkX graph and adds it to a Plotly figure as a 3D scatter plot. 
    The nodes of the graph are represented as markers in the scatter plot, and the edges are represented as lines.

    Parameters:
    G (networkx.classes.graph.Graph): The graph to be added to the figure. Each node of the graph must have a 'pos' attribute containing a 3-tuple 
    of its (x, y, z) coordinates.
    fig (plotly.graph_objs._figure.Figure): The figure to which the graph will be added.
    node_color (str or list, optional): Color(s) of the nodes. If `None` (default), nodes are colored `'red'` (note: nodes are invisible when `node_opacity=0`).
    edge_color (str or dict, optional): Color of the edges. Can be a single color string (default `'grey'`) or a `dict` mapping `(u, v)` edge tuples to color strings (edges missing from the dict default to `'grey'`), grouping edges into one trace per color.
    node_size (int or float, optional): Marker size for the nodes. Defaults to `3`.
    node_opacity (float, optional): Opacity of the node markers. Defaults to `0`.

    Returns:
    None. The graph is added directly to the figure.
    """
    pos = nx.get_node_attributes(G, 'pos')
    attribute_nodes = set(attr for node, data in G.nodes(data=True) for attr in data.keys())
    if 'stack' in attribute_nodes:
        node_type = nx.get_node_attributes(G,'stack')
    else:
        node_type = 0
    
    edge_x = []
    edge_y = []
    edge_z = []
    edge_traces = {}
    for edge in G.edges():
        if len(pos[edge[0]]) == 2:
            x0, y0 = pos[edge[0]]
            z0 = 0
            x1, y1 = pos[edge[1]]    
            z1 = 0
        elif len(pos[edge[0]]) == 3:
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])
        edge_color_value = edge_color.get(edge, 'grey') if isinstance(edge_color, dict) else edge_color

        if edge_color_value not in edge_traces:
            edge_traces[edge_color_value] = {'x': [], 'y': [], 'z': []}

        edge_traces[edge_color_value]['x'].extend([x0, x1, None])
        edge_traces[edge_color_value]['y'].extend([y0, y1, None])
        edge_traces[edge_color_value]['z'].extend([z0, z1, None])

    for color, coords in edge_traces.items():
        edge_trace = go.Scatter3d(x=coords['x'], y=coords['y'], z=coords['z'], mode='lines',
                                  line=dict(color=color, width=4))
        fig.add_trace(edge_trace)

    node_x = []
    node_y = []
    node_z = []
    for node in G.nodes():
        if len(pos[node]) == 2:
            x, y = pos[node]
            z = 0
        elif len(pos[node]) == 3:
            x, y, z = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
    if node_color:
        node_trace = go.Scatter3d(x=node_x, y=node_y, z=node_z, mode='markers', marker=dict(color=node_color, size=node_size, line_width=0, opacity = node_opacity))
    else:
        node_color = 'red'
        node_trace = go.Scatter3d(x=node_x, y=node_y, z=node_z, mode='markers', marker=dict(color=node_color, size=node_size, line_width=0,opacity=node_opacity))

    fig.add_trace(node_trace)


def compute_edge_colors_from_ratios(ratio_dict, cmap_name='viridis'):
    """
    Compute edge colors from a dictionary of edge ratios and map them onto a continuous colormap.

    Parameters:
    ratio_dict (dict): A dictionary where keys are edges (tuples) and values are the ratios to be mapped to colors.
    cmap_name (str, optional): The name of the colormap to use. Default is 'viridis'.

    Returns:
    dict: A dictionary where keys are edges (tuples) and values are the corresponding hex color codes.
    """
    norm = plt.Normalize(vmin=min(ratio_dict.values()), vmax=max(ratio_dict.values()))
    cmap = plt.cm.get_cmap(cmap_name)

    edge_colors = {}
    for edge, ratio in ratio_dict.items():
        norm_ratio = norm(ratio)
        color = cmap(norm_ratio)
        hex_color = f'#{int(color[0] * 255):02x}{int(color[1] * 255):02x}{int(color[2] * 255):02x}'
        edge_colors[edge] = hex_color

    return edge_colors

def nx_to_topoDF(G, ball_type = "", spring_type = "", ks = None, etas = None, l0s = None, mass = 1, node_start_id = 0, spring_start_id = 0, coor_scale = 1, shift_ax = None, shift_val = 0):
    """
    Converts a networkx graph to two pandas DataFrames representing balls and springs.

    This function takes a networkx graph and converts it into two pandas DataFrames: one for the nodes 
    (balls) and one for the edges (springs). The function also allows for the assignment of various 
    properties to the balls and springs, such as type, spring constant, rest length, damping coefficient, 
    and mass. These properties can be either a single value or an iterable. They are assigned in the 
    following order of priority:
    1. If the property exists as an attribute in the NetworkX graph, this value is used.
    2. If the property is provided by the user, this value is used.
    3. If neither of the above are provided, a default value is used.

    Args:
        G (networkx.Graph): The input graph.
        ball_type (str or iterable, optional): The type of the balls. Defaults to an empty string.
        spring_type (str or iterable, optional): The type of the springs. Defaults to an empty string.
        ks (float or iterable, optional): The spring constant(s) for the springs. Defaults to None.
        etas (float or iterable, optional): The damping coefficient(s) for the springs. Defaults to None.
        l0s (float or iterable, optional): The rest length(s) for the springs. Defaults to None.
        mass (float or iterable, optional): The mass(es) of the balls. Defaults to 1.
        node_start_id (int, optional): The starting id for the nodes. Defaults to 0.
        spring_start_id (int, optional): The starting id for the springs. Defaults to 0.
        coor_scale (float, optional): Multiplicative scale factor applied to node coordinates. Defaults to 1.
        shift_ax (int or None, optional): Coordinate axis index (`0`, `1`, or `2`) to shift by `shift_val`. Defaults to None.
        shift_val (float, optional): Offset added along `shift_ax` when `shift_ax` is specified. Defaults to 0.
    
    Returns:
        tuple: A tuple containing two pandas DataFrames. The first DataFrame represents the balls and 
        the second represents the springs.
    """
    pos = nx.get_node_attributes(G, 'pos')
    node_list = list(G.nodes)
    if all([type(i) == int for i in node_list]):
        node_list.sort()
    node_dict = {node:node_list.index(node)+node_start_id for node in node_list}
    springs_list = [(u,v) for u,v,d in nx.to_edgelist(G)]
    springs_dict = {spring:springs_list.index(spring)+spring_start_id for spring in springs_list}
    attribute_nodes = set(attr for node, data in G.nodes(data=True) for attr in data.keys())
    attribute_edges = set(attr for edge1, edge2, data in G.edges(data=True) for attr in data.keys())
    if 'stack' in attribute_nodes:
        ball_type = nx.get_node_attributes(G,'stack')
    if 'type' in attribute_edges:
        spring_type = nx.get_edge_attributes(G,'type')
    if 'mass' in attribute_nodes:
        mass = nx.get_node_attributes(G,'mass')
    if 'k' in attribute_edges:
        ks = nx.get_edge_attributes(G,'k')
    if 'viscoelastic_coeff' in attribute_edges:
        etas = nx.get_edge_attributes(G,'viscoelastic_coeff')
    if 'l0' in attribute_edges:
        l0s = nx.get_edge_attributes(G,'l0')
    if 'l1' in attribute_edges:
        l1s = nx.get_edge_attributes(G,'l1')
    else:
        l1s = l0s

    print("creating balls_df")
    # Creating the balls DataFrame
    balls = pd.DataFrame(columns = BALLS_COLUMNS)
    for node in node_list:
        cur_ind = node_dict[node]
        cur_x = pos[node][0]*coor_scale-int(shift_ax=='x')*shift_val
        cur_y = pos[node][1]*coor_scale-int(shift_ax=='y')*shift_val
        cur_z = pos[node][2]*coor_scale-int(shift_ax=='z')*shift_val
        cur_neigbours = list([node_dict[neigh] for neigh in G.neighbors(node)])
        cur_stack = assign_iter_value(ball_type,cur_ind)
        cur_mass = assign_iter_value(mass, cur_ind)
        cur_ball = pd.DataFrame([[cur_ind, cur_x, cur_y, cur_z, cur_neigbours, cur_stack, cur_mass]])
        cur_ball.columns = BALLS_COLUMNS[:7]
        balls = pd.concat([balls, cur_ball])

    
    print("creating spring_df")    
    # creating the springs DataFrame
    springs = pd.DataFrame(columns = SPRINGS_COLUMNS)
    for spring in springs_list:
        cur_ind = springs_dict[spring]
        cur_x1 = pos[spring[0]][0]*coor_scale-int(shift_ax=='x')*shift_val
        cur_y1 = pos[spring[0]][1]*coor_scale-int(shift_ax=='y')*shift_val
        cur_z1 = pos[spring[0]][2]*coor_scale-int(shift_ax=='z')*shift_val
        cur_x2 = pos[spring[1]][0]*coor_scale-int(shift_ax=='x')*shift_val
        cur_y2 = pos[spring[1]][1]*coor_scale-int(shift_ax=='y')*shift_val
        cur_z2 = pos[spring[1]][2]*coor_scale-int(shift_ax=='z')*shift_val
        try:
            cur_k = assign_iter_value(ks, spring)
        except:
            print(spring)
            print(cur_ind)
            raise KeyError
        cur_l0 = assign_iter_value(l0s, spring)*coor_scale
        cur_l1 = assign_iter_value(l1s, spring)*coor_scale
        cur_dl = cur_l1 -  cur_l0
        cur_ball1 = node_dict[spring[0]]
        cur_ball2 = node_dict[spring[1]]
        cur_type = assign_iter_value(spring_type, spring)
        cur_eta = assign_iter_value(etas, spring)
        cur_spring = pd.DataFrame([[cur_ind,cur_x1,cur_y1,cur_z1,cur_x2,cur_y2,cur_z2,cur_k,
                                 cur_l0,cur_l1,cur_dl,cur_ball1,cur_ball2,cur_type,cur_eta]])
        cur_spring.columns = SPRINGS_COLUMNS
        springs = pd.concat([springs,cur_spring])
    balls = balls.reset_index(drop = True)
    springs = springs.reset_index(drop = True)
    return balls, springs

def assign_iter_value(prob_iter, ind ,strict = False):
    """
    Assigns a value from an iterable or returns the input if not iterable.

    This function checks if the first argument is iterable (excluding strings). If it is, 
    the function returns the value at the index specified by the second argument. If the 
    first argument is not iterable, it is returned as is.

    Args:
        prob_iter: The iterable to check or a single value.
        ind: The index of the value to return if the first argument is iterable.
        strict: If `True`, only lists, tuples, and dictionaries are considered iterable.

    Returns:
        The value at the specified index of the iterable, or the input value if it is not iterable.
    """
    if is_iterable(prob_iter, strict):
        return prob_iter[ind]
    else:
        return prob_iter

def is_iterable(variable,strict = False):
    """
    Checks if a variable is iterable.

    This function checks if a variable is iterable. It returns False if the variable is a string,
    as strings are technically iterable but often treated differently. If a TypeError is raised 
    when trying to iterate over the variable, the function also returns False.

    Args:
        variable: The variable to check.
        strict: If `True`, only lists, tuples, and dictionaries are considered iterable.

    Returns:
        bool: True if the variable is iterable, False otherwise.
    """
    try:
        if strict:
            if isinstance(variable, list) or isinstance(variable, tuple) or isinstance(variable, dict):
                return True
            return False
        if isinstance(variable,str):
            return False
        iter(variable)
        return True
    except TypeError:
        return False

def topodftoNx(Params, layer = 'all'):
    """
    This function converts a SpringLattice DataFrame to a NetworkX graph.

    Args:
    Params (object): A TopoSPAM SpringLattice object that contains two DataFrames, 'balls' and 'springs'. 
                     'balls' should have columns ['ID','x','y','z'].
    layer (str, optional): Stack layer to extract (e.g., `'top'`, `'bottom'`), or `'all'` for the full lattice.
                           Defaults to `'all'`.

    Returns:
    G (NetworkX graph): A graph where nodes are 'ID' and their attributes are tuples of ('x', 'y', 'z').
    """
    if layer == 'all':
        G = topo_mm.dftoGraph(Params.balls,Params.springs)
    else:
        layer_balls = Params.balls['stack'] == layer
        layer_springs = get_springs_between_nodes(Params,Params.balls[layer_balls]['ID'],param = 'stack', param_val = layer)
        G = topo_mm.dftoGraph(Params.balls[layer_balls], Params.springs[Params.springs['ID'].isin(layer_springs)])
    df = Params.balls[['ID','x','y','z']]
    pos = df.set_index('ID')[['x', 'y', 'z']].apply(tuple, axis=1).to_dict()
    nx.set_node_attributes(G, pos, 'pos')
    return G

def plytoNx(ply_path):
    """
    Converts a PLY file to a NetworkX graph.

    This function reads a PLY file, extracts the points and mesh data, and converts them into a NetworkX graph. The points are set as node 
    attributes in the graph.

    Args:
    ply_path (str): The path to the PLY file.

    Returns:
    G (networkx.Graph): The resulting NetworkX graph with points as node attributes.
    """
    ply_file = ply.read_ply(ply_path)
    df_p = ply_file['points']
    mesh = ply_file['mesh']
    all_edges = []
    for index, row in mesh.iterrows():
        # Get the vertex indices that define the face, excluding NaN or -1 (if present)
        vertices = [int(v) for v in row.dropna().values if v != -1]
        num_vertices = len(vertices)
        # Generate all unique edges within this face
        for i in range(num_vertices):
            for j in range(i + 1, num_vertices):
                u, v = sorted((vertices[i], vertices[j]))  # Sort for consistent representation
                all_edges.append((u, v))

    # Remove duplicate edges using a set
    unique_edges = list(set(all_edges))

    G = nx.from_edgelist(unique_edges)

    # Ensure all points are included as nodes
    pos = df_p[['x', 'y', 'z']]
    pos = pos.apply(lambda row: tuple(row), axis=1).to_dict()
    nx.set_node_attributes(G, pos, 'pos')
    return G


def connect_topos(topo1, topo2, mode='vertical', d=0, n=0, dist_mat=None, stacks=[], att_dict=None, avoid_overlap=False):
    """
    This function merges two TopoSPAM data structures (topo1 and topo2) and connects them based on the specified mode,
    including support for stack-based connections and avoiding overlapping edges in 'neighbours' mode, while
    respecting the convention that ball1 is from topo1 and ball2 is from topo2.

    Args:
    topo1, topo2 (list): Each topology is a TopoSPAM list containing two pandas DataFrames. The first DataFrame contains the balls and the second
    contains the springs.
    mode (str, optional): The mode of connection. It can be 'vertical', 'neighbours', or 'distance'. Default is 'vertical'.
    d (int, optional): The distance threshold to consider when mode is 'distance'. Default is 0.
    n (int, optional): The number of neighbours to consider when mode is 'neighbours'. Default is 0.
    dist_mat (numpy.ndarray, optional):  A distance matrix where its rows correspond to the indices of balls from
    topo1 and columns correspond to the indices of balls from topo2. The exact mapping between ball indices and matrix
    indices is handled by bidirectional dictionaries.
    It is required when mode is 'neighbours' or 'distance'. Default is None.
    stacks (list, optional): List of stack identifiers to filter balls in topo1 and topo2. Default is an empty list.
    att_dict (dict, optional): Dictionary of spring attributes. Default is None.
    avoid_overlap (bool, optional): If True, in 'neighbours' mode, the second loop (from topo2 to topo1) will only
                                     add connections that were not already established in the first loop,
                                     respecting the (topo1_ball_id, topo2_ball_id) convention. Default is False.


    Returns:
    list: A list containing two pandas DataFrames. The first DataFrame contains the merged balls and the second contains the merged springs.

    Raises:
    ValueError: If mode is 'neighbours' or 'distance' but dist_mat is not provided.
    TypeError: If mode is not 'vertical', 'neighbours', or 'distance'.
    """
    merged_balls = pd.concat([topo1[0], topo2[0]]).reset_index(drop=True)
    merged_springs = pd.concat([topo1[1], topo2[1]]).reset_index(drop=True)

    # Determine indices based on stack identifiers if provided
    if len(stacks) != 2:
        t1_ind = topo1[0]["ID"].tolist()
        t2_ind = topo2[0]["ID"].tolist()
    else:
        t1_ind = topo1[0][topo1[0]["stack"] == stacks[0]]['ID'].tolist()
        t2_ind = topo2[0][topo2[0]["stack"] == stacks[1]]['ID'].tolist()

    # Create mappings from ball indices to matrix indices and vice versa
    t1_mat2ind = {i: t1_ind[i] for i in range(len(t1_ind))}
    t2_mat2ind = {i: t2_ind[i] for i in range(len(t2_ind))}
    t1_ind2mat = {t1_ind[i]: i for i in range(len(t1_ind))}
    t2_ind2mat = {t2_ind[i]: i for i in range(len(t2_ind))}

    x_springs = pd.DataFrame(columns=SPRINGS_COLUMNS)
    # This set will store (ball1_id, ball2_id) where ball1_id is strictly from topo1 and ball2_id from topo2
    unique_cross_springs_tuples = set()

    if mode == 'vertical':
        pass
    elif mode == 'neighbours':
        if dist_mat is None:
            print("Mode requires distance matrix")
            raise ValueError

        # First loop: topo1 balls find neighbours in topo2
        for i in t1_ind: # i is a ball ID from topo1
            dist_vec = dist_mat[t1_ind2mat[i], :]
            # Ensure n does not exceed the number of available balls in topo2_ind
            actual_n = min(n, len(t2_ind))
            neighbours_mat_indices = list(np.argpartition(dist_vec, actual_n)[:actual_n])
            neighbours_ind = [t2_mat2ind[mat_i] for mat_i in neighbours_mat_indices] # neighbours_ind are ball IDs from topo2

            # Update neighbours for ball i
            merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + neighbours_ind)))

            for j in neighbours_ind: # j is a ball ID from topo2
                # Update neighbours for ball j
                merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                    merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(lambda x: list(set(x + [i])))

                # Add connection to our set, always as (topo1_ID, topo2_ID)
                unique_cross_springs_tuples.add((i, j))

        # Second loop: topo2 balls find neighbours in topo1
        if avoid_overlap:
            for j in t2_ind: # j is a ball ID from topo2
                dist_vec = dist_mat[:, t2_ind2mat[j]]
                # Find potential neighbours in topo1
                potential_neighbours_mat_indices = np.argsort(dist_vec)
                new_connections_count = 0

                for mat_i in potential_neighbours_mat_indices: # mat_i is matrix index for topo1
                    i = t1_mat2ind[mat_i] # i is a ball ID from topo1
                    # Check if this connection (i, j) already exists (following the topo1_ID, topo2_ID convention)
                    connection_tuple = (i, j)
                    if new_connections_count < n and connection_tuple not in unique_cross_springs_tuples:
                        # Add the new connection
                        merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                            merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(lambda x: list(set(x + [i])))
                        merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                            merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + [j])))

                        unique_cross_springs_tuples.add(connection_tuple)
                        new_connections_count += 1
                    if new_connections_count >= n:
                        break # We found 'n' new unique connections for this ball 'j'

        else:
            for j in t2_ind: # j is a ball ID from topo2
                dist_vec = dist_mat[:, t2_ind2mat[j]]
                actual_n = min(n, len(t1_ind))
                neighbours_mat_indices = list(np.argpartition(dist_vec, actual_n)[:actual_n])
                neighbours_ind = [t1_mat2ind[mat_i] for mat_i in neighbours_mat_indices] # neighbours_ind are ball IDs from topo1

                # Update neighbours for ball j
                merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                    merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(lambda x: list(set(x + neighbours_ind)))
                for i in neighbours_ind: # i is a ball ID from topo1
                    # Update neighbours for ball i
                    merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                        merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + [j])))
                    # Add connection to our set, always as (topo1_ID, topo2_ID)
                    unique_cross_springs_tuples.add((i, j))


    elif mode == 'distance':
        if dist_mat is None:
            print("Mode requires distance matrix")
            raise ValueError
        for i in t1_ind:
            dist_vec = dist_mat[t1_ind2mat[i], :]
            neighbours_ind = [t2_mat2ind[mat_i] for mat_i in np.where(dist_vec < d)[0]]

            merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + neighbours_ind)))
            for j in neighbours_ind:
                merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                    merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(lambda x: list(set(x + [i])))
                unique_cross_springs_tuples.add((i, j))

        if avoid_overlap:
            for j in t2_ind:
                dist_vec = dist_mat[:, t2_ind2mat[j]]
                # Find potential neighbours in topo1 within distance d
                potential_neighbours_mat_indices = np.where(dist_vec < d)[0]

                for mat_i in potential_neighbours_mat_indices:
                    i = t1_mat2ind[mat_i]
                    connection_tuple = (i, j)

                    # Only add if this connection wasn't already established in the first loop
                    if connection_tuple not in unique_cross_springs_tuples:
                        merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                            merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(lambda x: list(set(x + [i])))
                        merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                            merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + [j])))

                        unique_cross_springs_tuples.add(connection_tuple)
        else:
            for j in t2_ind:
                dist_vec = dist_mat[:, t2_ind2mat[j]]
                neighbours_ind = [t1_mat2ind[mat_j] for mat_j in np.where(dist_vec < d)[0]]

                merged_balls.loc[merged_balls['ID'] == j, 'neighbours'] = \
                    merged_balls.loc[merged_balls['ID'] == j, 'neighbours'].apply(
                        lambda x: list(set(x + neighbours_ind)))
                for i in neighbours_ind:
                    merged_balls.loc[merged_balls['ID'] == i, 'neighbours'] = \
                        merged_balls.loc[merged_balls['ID'] == i, 'neighbours'].apply(lambda x: list(set(x + [j])))
                    unique_cross_springs_tuples.add((i, j))

    else:
        print("Mode not supported, please read docstring")
        raise TypeError

    # Convert the set of unique spring tuples to a list for iteration
    x_springs_list = list(unique_cross_springs_tuples)

    cur_spring_id = len(merged_springs)
    if att_dict is None:
        k = 1
        eta = 0.5
        l0 = 1
        l1 = 1
        dl = l1 - l0
        type = 'cross'
    else:
        k = att_dict['k']
        eta = att_dict['eta']
        l0 = att_dict['l0']
        l1 = att_dict['l1']
        dl = att_dict['dl']
        type = att_dict['type']

    for spring in x_springs_list: # spring is now guaranteed to be (ball1_ID, ball2_ID) where ball1_ID from topo1
        ball1 = spring[0]
        ball2 = spring[1]
        x1 = merged_balls.loc[merged_balls['ID'] == ball1, 'x'].values[0]
        y1 = merged_balls.loc[merged_balls['ID'] == ball1, 'y'].values[0]
        z1 = merged_balls.loc[merged_balls['ID'] == ball1, 'z'].values[0]
        x2 = merged_balls.loc[merged_balls['ID'] == ball2, 'x'].values[0]
        y2 = merged_balls.loc[merged_balls['ID'] == ball2, 'y'].values[0]
        z2 = merged_balls.loc[merged_balls['ID'] == ball2, 'z'].values[0]
        x_springs.loc[len(x_springs)] = [cur_spring_id, x1, y1, z1, x2, y2, z2, k, l0, l1, dl, ball1, ball2, type, eta]
        cur_spring_id += 1

    merged_balls['neighbours'] = merged_balls['neighbours'].apply(lambda x: list(set(x)))
    merged_springs = pd.concat([merged_springs, x_springs]).reset_index(drop=True)
    return [merged_balls, merged_springs]

def align_axes(points_dict, center = True, return_transform = False):
    """
    This function aligns the major and minor axes of an ellipsoid with the x and y axes respectively.

    Parameters:
    points_dict (dict): A dictionary where the keys are point indices and the values are the xyz coordinates.
    center (bool, optional): If `True`, return points centered at the origin; if `False`, restore the original centroid. Defaults to `True`.
    return_transform (bool, optional): If `True`, also return the `(3, 3)` rotation matrix. Defaults to `False`.

    Returns:
    dict or tuple: Dictionary of rotated points `{index: [x, y, z]}`, or `(rotated_points_dict, rotation_matrix)` when `return_transform=True`.

    The function first calculates the centroid of the points and centers the points around the origin. 
    It then performs singular value decomposition (SVD) on the centered points. The columns of Vt 
    (the right-singular vectors) are the eigenvectors of the covariance matrix of the points, and they 
    correspond to the major and minor axes of the ellipsoid. The points are then rotated using this rotation matrix.
    """
    # Convert the dictionary to an array of points and keep track of the indices
    indices = np.array(list(points_dict.keys()))
    points = np.array(list(points_dict.values()))

    # Calculate the centroid of the points
    centroid = np.mean(points, axis=0)

    # Center the points
    centered_points = points - centroid

    # Perform singular value decomposition
    _, _, Vt = svd(centered_points)

    # The columns of Vt are the eigenvectors of the covariance matrix
    # The major and minor axes of the ellipsoid are aligned with the first and second eigenvectors
    rotation_matrix = Vt.T

    # Rotate the points
    rotated_points = np.dot(centered_points, rotation_matrix)

    if center == False:
        #return to uncentered position
        rotated_points += centroid
    
    # Convert the rotated points back to a dictionary
    rotated_points_dict = {index: list(point) for index, point in zip(indices, rotated_points)}
    if return_transform:
        return rotated_points_dict, rotation_matrix
    return rotated_points_dict

def calc_shape_metrics(Params, layers = ['top', 'bottom']):
    """
    Calculate curvature and separation metrics for two layers of a TopoSPAM object.

    Parameters:
        Params (object): A TopoSPAM SpringLattice object that contains two DataFrames, 'balls' and 'springs'. '
                         balls' should have columns ['ID','x','y','z'].
        layers (list): List containing names of the two layers to be analyzed. Default is ['top', 'bottom'].

    Returns:
        metrics_vec (list): List containing mean and standard deviation of Gaussian and mean curvatures
                            for both top and bottom layers, and mean, max, and standard deviation of separation
                            between the top and bottom layers.
    """

    top_nx = topodftoNx(Params, layer=layers[0])
    bot_nx = topodftoNx(Params, layer=layers[1])
    top_pos = list(nx.get_node_attributes(top_nx, 'pos').values())
    bot_pos = list(nx.get_node_attributes(bot_nx, 'pos').values())

    # Process top point cloud
    """top_pcd = o3d.geometry.PointCloud()
    top_pcd.points = o3d.utility.Vector3dVector(top_pos)
    top_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=6))
    top_pcd.normalize_normals()"""
    top_prin_curvs = compute_principal_curvatures(np.array(top_pos))
    top_gauss, top_mean = compute_gaussian_mean_curvatures(top_prin_curvs)

    # Process bottom point cloud
    """bot_pcd = o3d.geometry.PointCloud()
    bot_pcd.points = o3d.utility.Vector3dVector(bot_pos)
    bot_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=6))
    bot_pcd.normalize_normals()"""
    bot_prin_curvs = compute_principal_curvatures(np.array(bot_pos))
    bot_gauss, bot_mean = compute_gaussian_mean_curvatures(bot_prin_curvs)

    # Compute separation between top and bottom layers
    bot_kdtree = KDTree(bot_pos)
    distances, _ = bot_kdtree.query(top_pos, k=1)
    mean_sep = np.mean(distances)
    max_sep = np.max(distances)
    min_sep = np.min(distances)
    std_sep = np.std(distances)
    max_dev_top, signed_dev_top = calculate_vertical_deviation(np.array(top_pos))
    max_dev_bot, signed_dev_bot = calculate_vertical_deviation(np.array(bot_pos))

    metrics_vec = {'gauss_mean_top':np.mean(top_gauss), 'gauss_std_top':np.std(top_gauss), 'gauss_mean_bot':np.mean(bot_gauss), 'gauss_std_bot':np.std(bot_gauss),
                   'meancurv_top':np.mean(top_mean), 'meancurv_std_top':np.std(top_mean), 'meancurv_bot':np.std(bot_mean), 'meancurv_std_bot':np.std(bot_mean),
                   'sep_mean':mean_sep, 'sep_max':max_sep, 'sep_min':min_sep, 'sep_std':std_sep, 'vert_dev_max_top': max_dev_top,
                    'vert_dev_signed_top': signed_dev_top, 'vert_dev_max_bot': max_dev_bot, 'vert_dev_signed_bot': signed_dev_bot}
    return metrics_vec

def calculate_vertical_deviation(points_3d,alpha=0.1, layer_name_for_debug="layer"):
    """
       Calculates vertical deviation relative to the rim defined by an alpha shape,
       excluding rim points from extrema search. Assumes valid 3D point data.

       Parameters:
           points_3d (np.ndarray): Shape (N, 3) representing 3D coordinates.
                                   Assumed to have at least 3 points.
           alpha (float): The alpha parameter for alphashape. Requires tuning.
           layer_name_for_debug (str): Optional name for plot title during debugging.

       Returns:
           tuple: (max_deviation, signed_deviation).
                  Returns (np.nan, np.nan) or (0.0, 0.0) if rim cannot be determined
                  or no non-rim points exist. Let's use NaN for clearer failure indication.
   """

    # identify the rim

    points_xy = points_3d[:, :2]
    z_values = points_3d[:, 2]
    num_points = points_3d.shape[0]

    alpha_shape = alphashape.alphashape(points_xy, alpha)
    boundary_coords = []
    if alpha_shape is None or alpha_shape.is_empty:
        print(f"Warning: Alpha shape resulted in empty geometry for layer {layer_name_for_debug} (alpha={alpha}).")
        return np.nan, np.nan
    elif isinstance(alpha_shape, Polygon):
        boundary_coords = np.array(alpha_shape.exterior.coords)
    elif isinstance(alpha_shape, MultiPolygon):
        for poly in alpha_shape.geoms:
            boundary_coords.extend(list(poly.exterior.coords))
        boundary_coords = np.array(boundary_coords)
    elif isinstance(alpha_shape, (LineString, Point)) and hasattr(alpha_shape, 'coords'):
        boundary_coords = np.array(alpha_shape.coords)
    else:
        print(
            f"Warning: Alphashape returned unexpected geometry type ({type(alpha_shape)}) for layer {layer_name_for_debug}.")
        return np.nan, np.nan
    if len(boundary_coords) == 0:
        print(f"Warning: Failed to extract boundary coordinates from alpha shape for layer {layer_name_for_debug}.")
        return np.nan, np.nan
    kdtree = KDTree(points_xy)
    distances, indices = kdtree.query(boundary_coords)
    rim_indices = np.unique(indices)
    # identify the non-rim points z-values
    is_rim = np.zeros(num_points, dtype=bool)
    is_rim[rim_indices] = True
    non_rim_z_values = z_values[~is_rim]

    rim_z_values = z_values[rim_indices]
    rim_z_avg = np.mean(rim_z_values)

    if non_rim_z_values.size == 0:
        return 0.0, 0.0

    # find extrema among non-rim points
    min_z_non_rim = np.min(non_rim_z_values)
    max_z_non_rim = np.max(non_rim_z_values)

    # calculate deviations
    dev_down_raw = rim_z_avg - min_z_non_rim
    dev_up_raw = max_z_non_rim - rim_z_avg

    # use magnitudes for comparison and max_deviation calculation
    dev_down_mag = max(0.0, dev_down_raw)
    dev_up_mag = max(0.0, dev_up_raw)

    # determine metrics
    max_deviation = max(dev_down_mag, dev_up_mag)

    if dev_up_mag >= dev_down_mag:
        signed_deviation = dev_up_mag
    else:
        signed_deviation = -dev_down_mag

    if np.isclose(max_deviation, 0.0):
         signed_deviation = 0.0

    return max_deviation, signed_deviation

def compute_principal_curvatures(point_cloud, k_neighbors=30):
    """
    Estimates principal curvatures (k1, k2) at each point in a point cloud using scipy.spatial.KDTree.

    This function approximates principal curvatures by fitting a quadratic surface
    to the local neighborhood of each point and analyzing the second fundamental form.

    Args:
        point_cloud (np.ndarray): Nx3 array representing the point cloud.
        k_neighbors (int): Number of neighbors to consider for local surface fitting.

    Returns:
        tuple: A tuple containing two arrays:
            - k1 (np.ndarray): Nx1 array of maximum principal curvatures.
            - k2 (np.ndarray): Nx1 array of minimum principal curvatures.
    """

    n_points = point_cloud.shape[0]
    k1_values = np.zeros(n_points)
    k2_values = np.zeros(n_points)

    # Build KD-Tree using scipy.spatial.KDTree
    kdtree = KDTree(point_cloud)

    for i in range(n_points):
        point = point_cloud[i]
        distances, indices = kdtree.query(point, k=k_neighbors + 1) # +1 to exclude self
        neighborhood = point_cloud[indices[1:]] # Exclude the point itself

        if neighborhood.shape[0] < 3: # Need at least 3 points to fit a plane/quadratic
            k1_values[i] = np.nan
            k2_values[i] = np.nan
            continue

        pca = PCA(n_components=3)
        pca.fit(neighborhood)
        eigenvectors = pca.components_
        eigenvalues = pca.explained_variance_
        eigenvalue_indices_sorted = np.argsort(eigenvalues)
        normal = eigenvectors[eigenvalue_indices_sorted[0]]
        tangent_u = eigenvectors[eigenvalue_indices_sorted[1]]
        tangent_v = eigenvectors[eigenvalue_indices_sorted[2]]

        centered_neighborhood = neighborhood - point
        projected_neighborhood = np.zeros_like(centered_neighborhood)
        for j in range(neighborhood.shape[0]):
            projected_neighborhood[j] = [
                np.dot(centered_neighborhood[j], tangent_u),
                np.dot(centered_neighborhood[j], tangent_v),
                0]

        X = projected_neighborhood[:, 0]
        Y = projected_neighborhood[:, 1]
        Z = np.dot(centered_neighborhood, normal)

        A = np.column_stack([X**2, Y**2, X*Y, X, Y, np.ones_like(X)])
        b = Z

        try:
            coefficients, residuals, rank, singular_values = np.linalg.lstsq(A, b, rcond=None)
            a, b, c, d, e, f = coefficients
            Hessian = np.array([[2*a, c], [c, 2*b]])
            eigenvalues_hessian = np.linalg.eigvalsh(Hessian)
            k1, k2 = max(eigenvalues_hessian), min(eigenvalues_hessian)
            k1_values[i] = k1
            k2_values[i] = k2

        except np.linalg.LinAlgError:
            k1_values[i] = np.nan
            k2_values[i] = np.nan

    return list(zip(k1_values, k2_values))


def compute_gaussian_mean_curvatures(curvatures):
    """
    Compute Gaussian and mean curvatures from principal curvatures.
    Parameters:
        curvatures (np.array): Array of principal curvatures for each point in the point cloud.
    Returns:
        gaussian_curvatures (np.array): Array of Gaussian curvatures for each point.
        mean_curvatures (np.array): Array of mean curvatures for each point.
    """
    gaussian_curvatures = []
    mean_curvatures = []
    for curvature in curvatures:
        k1, k2 = curvature
        K = k1 * k2
        H = (k1 + k2) / 2
        gaussian_curvatures.append(K)
        mean_curvatures.append(H)
    return np.array(gaussian_curvatures), np.array(mean_curvatures)

def __set_AMP(val):
    """Private setter for global `AMP` (also forwards to `strain_patterns.set_AMP`)."""
    global AMP
    AMP = val
    stp.set_AMP(val)

def __get_AMP():
    """Private getter for global `AMP`."""
    return AMP

def __set_R(val):
    """Private setter for global `R` (also forwards to `strain_patterns.set_R`)."""
    global R
    R = val
    stp.set_R(val)

def __get_R():
    """Private getter for global `R`."""
    return R


def get_springs_between_nodes(Params, node_list, param, param_val, mode = 'ball'):
    """
    Identifies springs between nodes based on a specific parameter value.

    This function identifies springs in a system where both ends of the springs
    are connected to nodes that match a given parameter value.

    Args:
        Params: An object containing data on nodes ('balls') and springs.
        node_list (list): A list of node IDs to consider.
        param (str): The parameter column name to filter by (on `'balls'` if `mode='ball'`, or on `'springs'` if `mode='spring'`).
        param_val: The value of the parameter to match.
        mode (str, optional): Filtering mode: `'ball'` filters `Params.balls[param] == param_val`,
            `'spring'` filters `Params.springs[param] == param_val`. Defaults to `'ball'`.

    Returns:
        np.array: An array of spring IDs that connect nodes matching the specified parameter value.
    """

    if mode == 'ball':
        node_by_param = Params.balls[(Params.balls['ID'].isin(node_list))&(Params.balls[param]==param_val)]['ID'].values
        springs_by_param = Params.springs[
            Params.springs['ball1'].isin(node_by_param) & Params.springs['ball2'].isin(node_by_param)]['ID'].values
    elif mode == 'spring':
        node_by_param = Params.balls[(Params.balls['ID'].isin(node_list))]['ID'].values
        springs_by_param = Params.springs[
            Params.springs['ball1'].isin(node_by_param) & Params.springs['ball2'].isin(node_by_param)]
        springs_by_param = springs_by_param[springs_by_param[param] == param_val]['ID'].values
    else:
        return Params.springs
    return springs_by_param



def update_springs_l0_by_type(springs_df,spring_type,update_vals):
    """
    Updates specific spring properties in a DataFrame based on spring type.
    
    This function updates the 'l0' and 'l0_target' columns of springs in a DataFrame 
    that match a given spring type. It also calculates the difference between the 
    updated 'l0' and the existing 'l1' value, storing it in the 'dl' column.
    
    Args:
      springs_df (pd.DataFrame): A pandas DataFrame containing spring data. 
                                  The DataFrame is expected to have columns 
                                  including 'type', 'l0', 'l1', and 'l0_target' 
                                  (or similar names).
      spring_type (str): The specific spring type to update (based on the 'type' column).
      update_vals (pd.Series): A pandas Series containing the update values for 'l0' 
                                and 'l0_target'. The Series is expected to have an index 
                                matching the column names 'l0' and 'l0_target'.
    
    Returns:
      pd.DataFrame: The modified DataFrame with updated spring properties 
                    for the specified spring type.
    
    Raises:
      ValueError: If the 'type' column is not found in the DataFrame or 
                  if the update_vals Series does not have the expected indices.
    """
    cur_springs = springs_df[springs_df['type'] == spring_type]
    cur_springs['l0'] = update_vals
    cur_springs['l0_target'] = update_vals
    cur_springs['dl'] = cur_springs['l1']-cur_springs['l0']
    springs_df.update(cur_springs)
    return springs_df


def update_springs_l0_by_ids(springs_df, spring_ids, update_vals):
    """
    Updates specific spring properties in a DataFrame based on spring IDs.

    This function updates the 'l0' and 'l0_target' columns of springs in a DataFrame
    that match given spring IDs. It also calculates the difference between the
    updated 'l0' and the existing 'l1' value, storing it in the 'dl' column.

    Args:
        springs_df (pd.DataFrame): A pandas DataFrame containing spring data.
                                   The DataFrame is expected to have columns
                                   including 'ID', 'l0', 'l1', and 'l0_target'
                                   (or similar names).
        spring_ids (list): A list of specific spring IDs to update (based on the 'ID' column).
        update_vals (pd.Series): A pandas Series containing the update values for 'l0'
                                 and 'l0_target'. The Series is expected to have an index
                                 matching the column names 'l0' and 'l0_target'.

    Returns:
        pd.DataFrame: The modified DataFrame with updated spring properties
                      for the specified spring IDs.

    Raises:
        ValueError: If the 'ID' column is not found in the DataFrame or
                    if the update_vals Series does not have the expected indices.
    """

    cur_springs = springs_df[springs_df['ID'].isin(spring_ids)]
    cur_springs['l0'] = update_vals
    cur_springs['l0_target'] = update_vals
    cur_springs['dl'] = cur_springs['l1'] - cur_springs['l0']
    springs_df.update(cur_springs)
    return springs_df

def visulaize_cross_section(Params, fig, axs, orient = 'x_z', width = False, origin = 0, mode = 'overlap', full = False,
                            spring_ids = [], xlim_min=None, xlim_max=None, ylim_min=None, ylim_max=None):
    """
    Visualizes a 2D cross-section of a spring lattice, displaying initial and final states.

    This function extracts a cross-sectional slice of the lattice using `get_params_cross_section`
    and plots the balls and springs within that slice onto the provided Matplotlib axes.

    Parameters:
    ----------
    Params : object
        Lattice parameters object, expected to contain 'balls', 'springs',
        'init_positions', and 'final_positions' DataFrames.
    fig : matplotlib.figure.Figure
        The Matplotlib Figure object for plotting.
    axs : matplotlib.axes.Axes or array of Axes
        The Matplotlib Axes object(s) to draw on. A single Axes for 'overlap' mode,
        an array of two Axes for other modes.
    orient : str, optional
        Orientation of the cross-section plane ('x_z' or 'y_z'). Defaults to 'x_z'.
    width : float or bool, optional
        Width of the cross-sectional strip. If `False` (default), it's a zero-width cut at `origin`.
    origin : float, optional
        Starting coordinate for the cross-section along the axis perpendicular to `orient`. Defaults to 0.
    mode : str, optional
        Visualization mode: 'overlap' (initial and final states on same axes, default)
        or any other value (initial on `axs[0]`, final on `axs[1]`).
    full : bool, optional
        Passed to `get_params_cross_section`; `True` includes all spring types. Defaults to `False`.
    spring_ids : list, optional
        Optional list of spring IDs specifying an exact cross-section path instead of geometric slicing. Defaults to `[]`.
    xlim_min : float, optional
         Minimum x-axis limit for the plot.
     xlim_max : float, optional
         Maximum x-axis limit for the plot.
     ylim_min : float, optional
         Minimum y-axis limit for the plot.
     ylim_max : float, optional
         Maximum y-axis limit for the plot.
    Returns:
    -------
    tuple:
        (matplotlib.figure.Figure, matplotlib.axes.Axes or array of Axes)
        The updated Figure and Axes objects.
    """
    if not width:
        width = 0
    if not ('init_positions' in dir(Params) and 'final_positions' in dir(Params)):
        print(dir(Params))
        print('No initial positions or final positions defined.')
        return None
    if spring_ids == []:
        cur_params = get_params_cross_section(Params, orient, width, origin, full=full)
    else:
        cur_params = get_params_cross_section_by_spring_list(Params, spring_ids)
    if orient == 'x_z':
        x = 'x'
        y = 'z'
    elif orient == 'y_z':
        x = 'y'
        y = 'z'
    else:
        x = 'x'
        y = 'y'
    cur_params.springs.reset_index(drop = True, inplace = True)
    title = "Full cross-section" if full else "Apical cross-section"
    if mode == 'overlap':
        fig, axs = TopoSPAM.visualize(cur_params, ax=axs, fig=fig, mode="discrete", state="final", x=x, y=y,
                                      title=title, show_cbar=False,line_color='blue', label='final',
                                      xlim_min=xlim_min, xlim_max=xlim_max, ylim_min=ylim_min, ylim_max=ylim_max)
        fig, axs = TopoSPAM.visualize(cur_params, ax=axs, fig=fig, mode="discrete", state="initial", x=x, y=y,
                                      title=title, show_cbar=False,line_color='red', label='inital',
                                      xlim_min=xlim_min, xlim_max=xlim_max, ylim_min=ylim_min, ylim_max=ylim_max)
    else:
        fig, axs[0] = TopoSPAM.visualize(cur_params, ax=axs[0], fig=fig, mode="discrete", state="initial", x=x, y=y,
                                        title="Initial cross-section", show_cbar=False, xlim_min=xlim_min, xlim_max=xlim_max, ylim_min=ylim_min, ylim_max=ylim_max)
        fig, axs[1] = TopoSPAM.visualize(cur_params, ax=axs[1], fig=fig, mode="discrete", state="final", x=x, y=y,
                                        title="Final cross-section", show_cbar=False, xlim_min=xlim_min, xlim_max=xlim_max, ylim_min=ylim_min, ylim_max=ylim_max)
    return fig, axs


def find_balls_in_section(Params, orient = 'x_z', width = 1, origin = 0):
    """
    Find balls in a given section from the origin with a specified width.

    This function filters the balls in the given Params object based on the specified
    orientation, width, and origin. The orientation can be either 'x_z' or 'y_z', and
    the function will return balls within the specified section.

    Parameters:
    Params (object): An object containing the balls data, typically as an attribute
                     named 'balls', which should be a DataFrame.
    orient (str): The orientation to filter by. Acceptable values are 'x_z' and 'y_z'.
                  Default is 'x_z'.
    width (float, optional): The width of the section to filter by. Default is 1.
    origin (float, optional): The starting point (origin) of the section. Default is 0.

    Returns:
    DataFrame: A pandas DataFrame containing the balls within the specified strip.
               If the orientation is not supported, an empty list is returned.
    """
    balls = Params.balls
    low = origin
    high = origin + width
    if orient == 'x_z':
        balls = balls[(balls['y']>=low)&(balls['y']<=high)]
    elif orient == 'y_z':
        balls = balls[((balls['x']>=low)&(balls['x']<=high))]
    else:
        print('orientation not supported')
        balls = []
    return balls

def get_params_cross_section(Params, orient = 'x_z', width = 1, origin = 0, full = False):
    """
    Extracts a cross-sectional subset of parameters from the given Params object.

    This function creates a temporary SpringLatticeParameters object and populates it
    with balls and springs data filtered by the specified orientation, width, and origin.
    It also includes initial, final, and current positions if they are present in the Params object.

    Parameters:
    Params (object): An object containing the parameters, typically with attributes
                     'balls' (DataFrame) and 'springs' (DataFrame).
    orient (str): The orientation to filter by. Acceptable values are 'x_z' and 'y_z'.
                  Default is 'x_z'.
    width (float, optional): The width of the cross-sectional strip to filter by. Default is 1.
    origin (float, optional): The starting point (origin) of the cross-sectional strip. Default is 0.
    full (bool, optional): If `True`, include cross-layer/all spring types; otherwise only in-layer springs per stack. Default is `False`.

    Returns:
    object: A new SpringLatticeParameters object containing the filtered data for the specified section.
    """
    temp_params = TopoSPAM.SpringLatticeParameters()
    temp_params.balls = find_balls_in_section(Params, orient = orient, width = width, origin = origin)
    stacks = np.unique(Params.balls['stack'])
    temp_springs = []
    for stack in stacks:
        if not full:
            if not 'basal' in stack:
                temp_springs.append(Params.springs[Params.springs['ID'].isin(get_springs_between_nodes(Params,temp_params.balls['ID'],'stack',stack))])
        else:
            temp_springs.append(Params.springs[Params.springs['ID'].isin(
                get_springs_between_nodes(Params, temp_params.balls['ID'], 'stack', stack))])
    temp_params.springs = pd.concat(temp_springs)
    if 'init_positions' in dir(Params):
        temp_params.init_positions = Params.init_positions[Params.init_positions.index.isin(temp_params.balls['ID'])]
    if 'final_positions' in dir(Params):
        temp_params.final_positions = Params.final_positions[Params.final_positions.index.isin(temp_params.balls['ID'])]
    if 'current_positions' in dir(Params):
        temp_params.current_positions = Params.current_positions[Params.current_positions.index.isin(temp_params.balls['ID'])]
    return temp_params

def get_params_cross_section_by_spring_list(Params, spring_ids):
    """
    Extracts a cross-sectional subset of parameters from the given Params object
    based on a provided list of spring IDs.

    This function creates a new SpringLatticeParameters object and populates it
    with springs data filtered by the specified spring IDs, and then identifies
    all balls connected to these springs. It also includes initial, final, and
    current positions for these balls if they are present in the original Params object.

    Parameters:
    Params (object): An object containing the parameters, typically with attributes
                     'balls' (DataFrame) and 'springs' (DataFrame), and potentially
                     'init_positions', 'final_positions', and 'current_positions'.
                     'balls' DataFrame is expected to have an 'ID' column.
                     'springs' DataFrame is expected to have 'ID', 'ball1' (node 1 ID),
                     and 'ball2' (node 2 ID) columns.
    spring_ids (list): A list of integer IDs of the springs to include in the cross-section.

    Returns:
    object: A new TopoSPAM.SpringLatticeParameters object containing the filtered data
            for the specified section.
    """

    temp_params = TopoSPAM.SpringLatticeParameters()
    temp_params.springs = Params.springs[Params.springs['ID'].isin(spring_ids)].copy()
    connected_ball_ids = pd.unique(
        temp_params.springs[['ball1', 'ball2']].values.flatten()
    )
    temp_params.balls = Params.balls[Params.balls['ID'].isin(connected_ball_ids)].copy()

    if hasattr(Params, 'init_positions'):
        temp_params.init_positions = Params.init_positions[
            Params.init_positions.index.isin(temp_params.balls['ID'])
        ].copy()
    if hasattr(Params, 'final_positions'):
        temp_params.final_positions = Params.final_positions[
            Params.final_positions.index.isin(temp_params.balls['ID'])
        ].copy()
    if hasattr(Params, 'current_positions'):
        temp_params.current_positions = Params.current_positions[
            Params.current_positions.index.isin(temp_params.balls['ID'])
        ].copy()
    return temp_params

def plot_phase_diagram_from_df(df, x_param, y_param, metric_base, measure, layers_to_plot=None,alpha=0.6,
                               marker_edgecolor='black', marker_linewidth=0.5, jitter_amount=0.01):
        """
        Plots a phase diagram for a specific measure of a given metric, allowing selection of layers,
        showing 'top' and 'bot' relative layers, with enhancements for readability.

        Args:
            df (pd.DataFrame): DataFrame containing the simulation results.
            x_param (str): The column name for the x-axis.
            y_param (str): The column name for the y-axis.
            metric_base (str): The base of the metric to plot ('gauss', 'meancurv', 'sep', 'vert_dev').
            measure (str): The specific measure to plot ('mean', 'std', 'min', 'max', 'signed').
            layers_to_plot (list, optional): A list of strings specifying which main layers to include
                                             (e.g., ['Top', 'apical', 'Bottom']). If None, all layers
                                             will be included by default.
            alpha (float): Transparency of the markers (0.0 to 1.0). Default is 0.6.
            marker_edgecolor (str): Color of the marker edge. Default is 'black'.
            marker_linewidth (float): Line width of the marker edge. Default is 0.5.
            jitter_amount (float): Maximum random offset to apply to X and Y coordinates to separate
                                    overlapping points. Default is 0.01 (as a fraction of axis range).
                                    Set to 0 for no jitter.
        """
        layer_markers = {
            ('Top', 'top'): 'o', ('Top', 'bot'): 'v',
            ('apical', 'top'): '^', ('apical', 'bot'): 'D',
            ('Bottom', 'top'): 's', ('Bottom', 'bot'): 'P'
        }

        df_actual_layers_prefixes = ['apical', 'Top', 'Bottom']

        if layers_to_plot is not None:
            actual_layers_for_iteration = [l for l in df_actual_layers_prefixes if l in layers_to_plot]
        else:
            actual_layers_for_iteration = df_actual_layers_prefixes

        columns_to_plot = []

        if x_param not in df.columns or y_param not in df.columns:
            print(f"Error: '{x_param}' or '{y_param}' not found in the DataFrame columns.")
            return

        print("\n--- DEBUGGING COLUMN SEARCH ---")
        print(f"DataFrame columns available: {list(df.columns)}")
        print(f"Requested metric_base: '{metric_base}'")
        print(f"Requested measure: '{measure}'")
        print(f"Layers to include in plot: {actual_layers_for_iteration}")

        for layer_prefix_df_case in actual_layers_for_iteration:
            print(f"\nAttempting to find columns for layer: '{layer_prefix_df_case}'")

            current_metric_part = metric_base.lower()

            if metric_base.lower() == 'vert_dev':
                col_base_pattern = f'{layer_prefix_df_case}_{current_metric_part}_{measure.lower()}'
                for relative_layer in ['top', 'bot']:
                    constructed_col_name = f'{col_base_pattern}_{relative_layer}'
                    print(f"  Attempting to match: '{constructed_col_name}'")
                    if constructed_col_name in df.columns:
                        columns_to_plot.append(constructed_col_name)
                        print(f"  --> FOUND: '{constructed_col_name}'")
            elif metric_base.lower() == 'sep':
                constructed_col_name = f'{layer_prefix_df_case}_sep_{measure.lower()}'
                print(f"  Attempting to match (sep): '{constructed_col_name}'")
                if constructed_col_name in df.columns:
                    columns_to_plot.append(constructed_col_name)
                    print(f"  --> FOUND (sep): '{constructed_col_name}'")
            else:  # For 'gauss' and 'meancurv'
                col_base_pattern = f'{layer_prefix_df_case}_{current_metric_part}_{measure.lower()}'
                if current_metric_part =='meancurv' and measure.lower() == 'mean':
                    col_base_pattern = f'{layer_prefix_df_case}_{current_metric_part}'
                for relative_layer in ['top', 'bot']:
                    constructed_col_name = f'{col_base_pattern}_{relative_layer}'
                    print(f"  Attempting to match: '{constructed_col_name}'")
                    if constructed_col_name in df.columns:
                        columns_to_plot.append(constructed_col_name)
                        print(f"  --> FOUND: '{constructed_col_name}'")

        print("\n--- END DEBUGGING COLUMN SEARCH ---")

        print(f"Final list of columns to plot: {columns_to_plot}")

        if not columns_to_plot:
            print(
                f"No data found for {metric_base} with measure '{measure}' in selected layers after column search. No plot generated.")
            return

        fig, ax = plt.subplots(figsize=(10, 8))

        all_metric_values = []
        for col in columns_to_plot:
            all_metric_values.extend(df[col].dropna().tolist())

        if not all_metric_values:
            print(
                f"No non-NaN data found for {metric_base} with measure '{measure}' in selected layers after dropping NaNs. Closing empty plot.")
            plt.close(fig)
            return

        min_val = np.nanmin(all_metric_values)
        max_val = np.nanmax(all_metric_values)
        norm = cm.colors.Normalize(vmin=min_val, vmax=max_val)
        cmap = cm.viridis

        # Calculate jitter amounts if needed
        x_range = df[x_param].max() - df[x_param].min()
        y_range = df[y_param].max() - df[y_param].min()
        # Ensure jitter_amount is not too large relative to data range
        actual_jitter_x = jitter_amount * x_range if x_range > 0 else 0
        actual_jitter_y = jitter_amount * y_range if y_range > 0 else 0

        for metric_col in columns_to_plot:
            layer_prefix_from_col = metric_col.split('_')[0]

            relative_layer = None
            if metric_col.endswith('_top'):
                relative_layer = 'top'
            elif metric_col.endswith('_bot'):
                relative_layer = 'bot'

            marker_key_tuple = (layer_prefix_from_col, relative_layer) if relative_layer else (layer_prefix_from_col,
                                                                                               'mean')

            marker = layer_markers.get(marker_key_tuple, 'o')

            color_values = df[metric_col].values
            normalized_colors = cmap(norm(color_values))

            # Apply jitter
            x_coords = df[x_param] + np.random.uniform(-actual_jitter_x, actual_jitter_x, len(df))
            y_coords = df[y_param] + np.random.uniform(-actual_jitter_y, actual_jitter_y, len(df))

            ax.scatter(x_coords, y_coords,
                       c=normalized_colors, marker=marker,
                       label=metric_col, alpha=alpha,
                       edgecolors=marker_edgecolor, linewidths=marker_linewidth)

        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        ax.set_title(f'{metric_base} ({measure}) vs {x_param} vs {y_param} (color={metric_base})')
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=metric_base)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(),title='Layer (Relative)',
                  loc='upper center', bbox_to_anchor=(0.5, -0.15),
                  ncol=2, borderaxespad=0.)
        plt.grid(True)
        plt.tight_layout()
        return fig

def _find_shortest_path_in_graph_section(Params, layer, orient, cut_coordinate_value, thickness):
    """
    Internal helper to find the shortest path within a given section,
    operating on a graph derived from the provided Params object and layer.

    Parameters:
    Params (object): Lattice parameters object containing `balls` and `springs`.
    layer (str): Stack layer name (or `'full'`) passed to `topodftoNx`.
    orient (str): Cross-section orientation (`'x_z'` or `'y_z'`).
    cut_coordinate_value (float): Center coordinate of the slice along the perpendicular axis.
    thickness (float): Width of the slice strip around `cut_coordinate_value`.

    Returns:
    tuple: `(path_node_ids, path_spring_ids)` lists, or `([], [])` if no path is found.
    """
    origin = cut_coordinate_value - thickness / 2
    width = thickness

    G_target = topodftoNx(Params, layer=layer)
    if G_target.number_of_nodes() < 2:
        print("Early exit: G_target has less than 2 nodes.")
        return [], []

    temp_params_for_section = TopoSPAM.SpringLatticeParameters()

    if layer == 'full':
        temp_params_for_section.balls = Params.balls[Params.balls['ID'].isin(list(G_target.nodes()))].copy()
    else:
        if 'stack' not in Params.balls.columns:
            print("Warning: 'stack' column not found in Params.balls. Cannot filter by specific layer for sectioning.")
            return [], []
        temp_params_for_section.balls = Params.balls[Params.balls['stack'] == layer].copy()
    if temp_params_for_section.balls.empty:
        print("Early exit: No balls in temp_params_for_section after layer filtering.")
        return [], []

    balls_in_section_df = find_balls_in_section(temp_params_for_section, orient=orient, width=width, origin=origin)
    balls_in_section_df = balls_in_section_df[balls_in_section_df['ID'].isin(list(G_target.nodes()))].copy()

    if balls_in_section_df.empty:
        print("Early exit: balls_in_section_df is empty after graph node filtering.")
        return [], []

    ball_ids_in_section = set(balls_in_section_df['ID'].tolist())
    subgraph = G_target.subgraph(ball_ids_in_section).copy()
    if subgraph.number_of_nodes() < 2 or subgraph.number_of_edges() == 0:
        print("Early exit: Subgraph has less than 2 nodes or no edges.")
        return [], []

    coords = balls_in_section_df.set_index('ID').loc[list(subgraph.nodes()), ['x', 'y', 'z']].values
    ball_ids_array = np.array(list(subgraph.nodes()))
    if len(coords) < 2:
        print("Early exit: Less than 2 coordinates to calculate distance.")
        return [], []

    distances = distance.squareform(distance.pdist(coords, 'euclidean'))
    max_dist_indices = np.unravel_index(np.argmax(distances), distances.shape)

    source_node = ball_ids_array[max_dist_indices[0]]
    target_node = ball_ids_array[max_dist_indices[1]]
    source_row = balls_in_section_df[balls_in_section_df['ID'] == source_node]
    target_row = balls_in_section_df[balls_in_section_df['ID'] == target_node]
    source_pos = source_row[['x', 'y', 'z']].values[0]
    target_pos = target_row[['x', 'y', 'z']].values[0]

    if source_node == target_node:
        print("Early exit: Source and target nodes are the same.")
        return [], []

    if not nx.has_path(subgraph, source_node, target_node):
        print(f"Early exit: No path found between {source_node} and {target_node} in subgraph.")
        return [], []

    try:
        path_nodes = nx.shortest_path(subgraph, source=source_node, target=target_node)

    except nx.NetworkXNoPath:
        print("Early exit: NetworkXNoPath exception caught.")
        return [], []

    if len(path_nodes) < 2:
        print("Early exit: Path has less than 2 nodes.")
        return [], []

    spring_ids_in_line = []
    for i in range(len(path_nodes) - 1):
        u = path_nodes[i]
        v = path_nodes[i + 1]
        edge_data = G_target.get_edge_data(u, v)
        if edge_data and 'ID' in edge_data:
            spring_ids_in_line.append(edge_data['ID'])
        else:
            edge_data = G_target.get_edge_data(v, u)
            if edge_data and 'ID' in edge_data:
                spring_ids_in_line.append(edge_data['ID'])
            else:
                print(f"Warning: Spring ID not found for edge ({u}, {v}) in path for section. Skipping.")

    return spring_ids_in_line, path_nodes


def find_shortest_path_spring_ids_in_cross_section(Params,orient='x_z',
                                                   origin=0,thickness=0,layer='full'):
    """
    Finds the spring IDs forming the shortest path cross-section.
    The center of the cut is defined by a coordinate value.

    Parameters:
    Params (object): A TopoSPAM SpringLattice object.
    orient (str): The orientation of the cut ('x_z' for y-cut, 'y_z' for x-cut).
    origin (float): The coordinate value defining the center of the cut.
    thickness (float): The thickness of the cut strip. Should be small to define a 'line'.
    layer (str): Specifies which stack layer(s) to consider:
                 - 'full': (Default) Find a line in each unique stack type and combine results.
                 - <stack_name>: (e.g., 'basal_layer') Only consider balls/springs from this specific stack.

    Returns:
    list: A list of unique integer IDs of the springs forming the shortest path line(s).
          Returns an empty list if no line is found.
    """
    all_found_spring_ids = []

    if layer == 'full':
        if 'stack' not in Params.balls.columns:
            print("Warning: 'stack' column not found in Params.balls. Cannot process 'full' layer. Returning empty.")
            return []

        unique_stacks = Params.balls['stack'].unique()
        for stack_name in unique_stacks:
            spring_ids, _ = _find_shortest_path_in_graph_section(
                Params, stack_name, orient, origin, thickness
            )

            if spring_ids:
                all_found_spring_ids.extend(spring_ids)
            else:
                print(f"No shortest path found for stack '{stack_name}'.")
    elif layer == 'apical':
        spring_ids, _ = _find_shortest_path_in_graph_section(
            Params, 'top', orient, origin, thickness
        )
        all_found_spring_ids.extend(spring_ids)
        spring_ids, _ = _find_shortest_path_in_graph_section(
            Params, 'bottom', orient, origin, thickness
        )
        all_found_spring_ids.extend(spring_ids)
    else:
        if 'stack' not in Params.balls.columns:
            print("Warning: 'stack' column not found in Params.balls. Cannot process specific layer. Returning empty.")
            return []
        spring_ids, _ = _find_shortest_path_in_graph_section(
            Params, layer, orient, origin, thickness
        )
        all_found_spring_ids.extend(spring_ids)

    return list(set(all_found_spring_ids))


def lense_setup(params, curv = 'uniform', h_rescale = 4, stacks = ['top','bottom']):
    """
    Applies a thin lens projection to the z-coordinates of balls and updates related parameters.

    This function modifies the z-coordinates of the 'balls' within the input `params` object
    to simulate projection through a thin lens. It offers different curvature profiles
    ('uniform', 'RPE', 'NE') and allows for rescaling the initial z-coordinates.
    It also applies an elliptical scaling to the y-coordinates and updates the spring
    network and initial positions based on the new ball positions. Finally, it loads
    a strain pattern.

    Args:
        params: A TopoSPAM params object
        curv (str, optional): The type of curvature to apply. Can be 'uniform', 'RPE',
            or 'NE'. Defaults to 'uniform'.
            - 'uniform': Applies a uniform parabolic curvature to all balls.
            - 'RPE': Applies a parabolic curvature with a smaller coefficient to the
              'top' stack and a larger coefficient to the 'bottom' stack.
            - 'NE': Applies no curvature (coefficient 0) to the 'top' stack and a
              parabolic curvature to the 'bottom' stack.
        h_rescale (int, optional): A scaling factor applied to the original z-coordinates
            before adding the curvature. Defaults to 4.
        stacks (list, optional): A list of two strings specifying the labels used to
            identify the 'top' and 'bottom' stacks in the 'stack' column of the
            `params.balls` DataFrame. Defaults to ['top', 'bottom'].

    Returns:
        The modified `params` object with updated 'balls' (z and y coordinates),
        'springs', 'init_positions', and loaded strain pattern.
    """
    # projecting on a thin lense
    if curv == 'uniform':
        params.balls["z"] = 0.05* (params.balls['x']**2 + params.balls['y']**2) + h_rescale*params.balls['z']
    else:
        top_b = params.balls[params.balls['stack']==stacks[0]]
        bot_b = params.balls[params.balls['stack']==stacks[1]]
        if curv == 'RPE':
            top_b['z'] = 0.05*(top_b['x']**2+top_b['y']**2)+h_rescale*top_b['z']
            bot_b['z'] = 0.3*(bot_b['x']**2+bot_b['y']**2)+h_rescale*bot_b['z']
            params.balls.update(top_b)
            params.balls.update(bot_b)
        elif curv == 'NE':
            top_b['z'] = 0*(top_b['x']**2+top_b['y']**2)+h_rescale*top_b['z']
            bot_b['z'] = 0.05*(bot_b['x']**2+bot_b['y']**2)+h_rescale*bot_b['z']
            params.balls.update(top_b)
            params.balls.update(bot_b)
        elif curv == 'flat':
            params.balls["z"] = h_rescale*params.balls['z']
        else:
            params.balls["z"] = 0.05* (params.balls['x']**2 + params.balls['y']**2) + h_rescale*params.balls['z']

    # Uncomment for eliptical lense
    elliptic_scale = 0.75
    params.balls["y"] = elliptic_scale * params.balls['y']

    params.springs = TopoSPAM.update_springs(params.springs, params.balls[['x', 'y', 'z']])
    params.init_positions = params.balls[['x','y','z']]
    TopoSPAM.set_current_positions(params)

    params.lambda_tensor_diagonal = [stp.unit,stp.unit,stp.unit]
    params = TopoSPAM.load_strain_pattern(params, use_init = True)
    return params


def interactive_xsection_shape_labeling_jupyter(xsection_dict, cent, w,
                                                save_filename="labeled_xsection_shapes_progress.pkl",
                                                save_interval=50):
    """
    Iterates through xz cross-sections, displays them ONE AT A TIME
    in a Jupyter Notebook with a progress bar, prompts for user input
    on the 'shape', and stores this input in a new dictionary keyed by
    the original xsection_dict keys. Includes periodic saving for progress.

    Args:
        xsection_dict (dict): Dictionary containing cross-section data.
        cent (list or tuple): Origin coordinates for visualization.
        w (float): Width parameter for the visualization.
        save_filename (str): Name of the file to save/load progress.
        save_interval (int): How often (in number of cross-sections) to save progress.

    Returns:
        dict: A dictionary where keys are the same as xsection_dict, and values
              are the user-defined 'shape' strings.
    """
    shape_dict = {}
    total_xsections = len(xsection_dict)

    start_index = 0
    if os.path.exists(save_filename):
        clear_output(wait=True)  # Clear any previous output before asking
        print(f"Found existing progress file: '{save_filename}'.")
        resume_choice = input("Do you want to resume from where you left off? (yes/no): ").strip().lower()
        if resume_choice == 'yes':
            try:
                with open(save_filename, 'rb') as f:
                    shape_dict = pickle.load(f)
                start_index = len(shape_dict)
                print(f"Resuming from {start_index} already labeled cross-sections.")
            except Exception as e:
                print(f"Error loading progress file: {e}. Starting from scratch.")
                shape_dict = {}  # Reset if error
        else:
            print("Starting a new labeling session (existing progress file will be overwritten at first save).")

    # Sort keys to ensure consistent order, especially for resuming
    sorted_keys = list(xsection_dict.keys())
    keys_to_process = [k for k in sorted_keys if k not in shape_dict]

    # Use tqdm to show progress for only the remaining items
    for i, key in enumerate(tqdm(keys_to_process,
                                 initial=start_index,
                                 total=total_xsections,
                                 desc="Labeling Cross-Sections")):

        val = xsection_dict[key]

        if len(key) != 4:
            print(f"Skipping key {key}: Unexpected key format. Expected (a, ne, area, k).")
            continue

        a_range_val, ne_amp_range_val, area_amp_range_val, xsprings_k_val = key

        try:
            clear_output(wait=True)

            fig, ax_xz = plt.subplots(1, 1, figsize=(8, 6))

            if 'xz' in val and isinstance(val['xz'], (list, tuple)) and len(val['xz']) >= 2:
                bm.visulaize_cross_section(val['xz'][0], fig, ax_xz, origin=cent[1], width=w, full=True,
                                           spring_ids=val['xz'][1])
            else:
                print(f"Warning: 'xz' data not found or malformed for key {key}. Skipping visualization for this item.")
                plt.close(fig)
                shape_dict[key] = "SKIPPED_MALFORMED_DATA"  # Mark as skipped
                continue

            ax_xz.set_xlabel(f'ne={ne_amp_range_val:.2f}, area={area_amp_range_val:.2f}, k={xsprings_k_val:.2f}')
            ax_xz.set_title(f'X-Z Cross Section (a={a_range_val:.2f})')

            plt.tight_layout()
            display(fig)
            plt.close(fig)

            current_labeled_count = len(shape_dict)
            shape_input = input(
                f"[{current_labeled_count + 1}/{total_xsections}] Enter shape for (a={a_range_val:.2f}, ne={ne_amp_range_val:.2f}, area={area_amp_range_val:.2f}, k={xsprings_k_val:.2f}): ").strip()
            shape_dict[key] = shape_input

            if (current_labeled_count + 1) % save_interval == 0:
                with open(save_filename, 'wb') as f:
                    pickle.dump(shape_dict, f)
                print(f"Progress saved checkpoint: {len(shape_dict)} items labeled.")

        except Exception as e:
            clear_output(wait=True)
            print(f"\n--- AN ERROR OCCURRED AT KEY {key} ({len(shape_dict) + 1}/{total_xsections}) ---")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            response = input(
                "Type 'c' to continue (label this as 'ERROR'), 's' to skip this item, or 'q' to quit: ").strip().lower()
            if response == 'q':
                # Save current progress before exiting
                with open(save_filename, 'wb') as f:
                    pickle.dump(shape_dict, f)
                print(f"Progress saved before quitting: {len(shape_dict)} items labeled.")
                return shape_dict  # Exit the function
            elif response == 's':
                shape_dict[key] = "SKIPPED_DUE_TO_ERROR"
                continue  # Continue to the next iteration
            else:
                shape_dict[key] = f"ERROR: {str(e)[:100]}"
                continue  # Continue to the next iteration

    clear_output(wait=True)
    with open(save_filename, 'wb') as f:
        pickle.dump(shape_dict, f)
    print(f"Interactive shape labeling complete. All {len(shape_dict)} items saved to '{save_filename}'.")
    return shape_dict

def plot_xsections_by_k_and_group(xsection_dict, cent, w, target_xsprings_k, group_by_parameter, save_path="output_figures", only_xz = False):
    """
    Plots paired (xz and yz) cross-sections side-by-side from xsection_dict,
    filtered by a specific xsprings_k value, and grouped into separate
    figures based on another parameter. Each figure is saved to a file.

    Args:
        xsection_dict (dict): Dictionary containing cross-section data.
        cent (list or tuple): Origin coordinates.
        w (float): Width parameter for the visualization.
        target_xsprings_k (float or int): The xsprings_k value to filter by.
        group_by_parameter (str): The name of the parameter to group the plots by
                                   ('a_range', 'ne_amp_range', or 'area_amp_range').
        save_path (str, optional): The directory where the figures will be saved.
                                     Defaults to "output_figures".
        only_xz (bool, optional): If `True`, plot only the `xz` cross-section instead of paired `xz` and `yz` subplots.
                                  Defaults to `False`.
    """
    filtered_items = [(key, val) for key, val in xsection_dict.items() if len(key) == 4 and key[-1] == target_xsprings_k]

    if not filtered_items:
        print(f"No data found for xsprings_k = {target_xsprings_k}")
        return

    group_values = {}
    param_indices = {'a_range': 0, 'ne_amp_range': 1, 'area_amp_range': 2}

    if group_by_parameter not in param_indices:
        print(f"Invalid group_by_parameter: '{group_by_parameter}'. Must be one of {list(param_indices.keys())}")
        return

    group_index = param_indices[group_by_parameter]

    # Group the filtered items by the specified parameter
    for key, val in filtered_items:
        group_val = key[group_index]
        if group_val not in group_values:
            group_values[group_val] = []
        group_values[group_val].append((key, val))

    # Create the save directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)

    # Create a separate figure for each group and save it
    for group_val, items_in_group in group_values.items():
        num_entries = len(items_in_group)
        if only_xz:
            total_subplots = num_entries
        else:
            total_subplots = num_entries * 2
        cols = int(math.ceil(math.sqrt(total_subplots)))
        rows = int(math.ceil(total_subplots / cols))

        fig, axs = plt.subplots(rows, cols, figsize=(8 * cols, 4 * rows))
        axs = axs.flatten()

        for i, (key, val) in enumerate(items_in_group):
            if only_xz:
                xz_index = i
            else:
                xz_index = 2 * i
                yz_index = 2 * i + 1
            a_range_val, ne_amp_range_val, area_amp_range_val, xsprings_k_val = key

            if xz_index < len(axs):
                ax_xz = axs[xz_index]
                bm.visulaize_cross_section(val['xz'][0], fig, ax_xz, origin=cent[1], width=w, full = True ,spring_ids = val['xz'][1])
                ax_xz.set_xlabel(f'ne={ne_amp_range_val:.2f}, area={area_amp_range_val:.2f}, k={xsprings_k_val:.2f}')
                ax_xz.set_title(f'xz (a={a_range_val:.2f})' if group_by_parameter != 'a_range' else f'xz')
            if not only_xz:
                if yz_index < len(axs):
                    ax_yz = axs[yz_index]
                    bm.visulaize_cross_section(val['yz'][0], fig, ax_yz, orient='y_z', origin=cent[0], width=w, full = True, spring_ids = val['yz'][1])
                    ax_yz.set_xlabel(f'ne={ne_amp_range_val:.2f}, area={area_amp_range_val:.2f}, k={xsprings_k_val:.2f}')
                    ax_yz.set_title('yz')
                    ax_yz.yaxis.set_label_position("right")
                    ax_yz.yaxis.tick_right()

        # Remove any unused subplots
        if total_subplots < len(axs):
            for i in range(total_subplots, len(axs)):
                fig.delaxes(axs[i])

        fig.suptitle(f"xsprings_k = {target_xsprings_k}, grouped by {group_by_parameter} = {group_val}")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        # Save the figure
        if only_xz:
            filename = f"k_{target_xsprings_k}_grouped_by_{group_by_parameter}_{group_val:.2f}_onlyxz.png"
        else:
            filename = f"k_{target_xsprings_k}_grouped_by_{group_by_parameter}_{group_val:.2f}.png"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath)
        plt.close(fig)  # Close the figure to free up memory

    print(f"Figures saved to: {save_path}")


