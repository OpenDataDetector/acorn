import logging
from typing import Optional, Tuple, Union
import torch
from torch_geometric.nn import radius
import numpy as np

from gnn4itk_cf.utils import map_tensor_handler

try:
    import frnn
    FRNN_AVAILABLE = True
    logging.warning("FRNN is available")
except ImportError:
    FRNN_AVAILABLE = False
    logging.warning("FRNN is not available, install it at https://github.com/murnanedaniel/FRNN. Using PyG radius instead.")
if not torch.cuda.is_available():
    FRNN_AVAILABLE = False
    logging.warning("FRNN is not available, as no GPU is available")

def conformal_mapping(x, y, z):
    """
    x, y, z: np.array([])
    return: 
    """
    # ref. 10.1016/0168-9002(88)90722-X
    r = x**2 + y**2
    u = x/r
    v = y/r
    # assuming the imapact parameter is small
    # the v = 1/(2b) - u x a/b - u^2 x epsilon x (R/b)^3
    pp, vv = np.polyfit(u, v, 2, cov=True)
    b = 0.5/pp[2]
    a = -pp[1]*b
    R = np.sqrt(a**2 + b**2)
    e = -pp[0] / (R/b)**3 # approximately equals to d0
    dev = 2*e*R / b**2

    magnetic_field = 2.0
    pT = 0.3*magnetic_field*R # in MeV
    # print(a, b, R, e, pT)

    p_rz = np.polyfit(np.sqrt(r), z, 2)
    pp_rz = np.poly1d(p_rz)
    z0 = pp_rz(abs(e))

    r3 = np.sqrt(r + z**2)
    p_zr = np.polyfit(r3, z, 2)
    cos_val = p_zr[0]*z0 + p_zr[1]
    theta = np.arccos(cos_val)
    eta = -np.log(np.tan(theta/2.))
    # phi = np.atan2(b, a)
    phi = np.arctan2(b, a)

    return e, z0, eta, phi, pT, dev

def create_track_features(event, num_hits, node_features):
    """
    Creates tracklike nodes and attach features and pt truth to the event
    """
    N = num_hits - 1
    unique_pids, unique_counts = torch.unique(event.particle_id, return_counts=True)
    long_particles = unique_pids[unique_counts >= N]

    tracks = []
    pts = []

    for pid in long_particles:
        try:
            pid_mask = event.particle_id == pid
            pid_edges = event.track_edges[:, pid_mask]
            starting_node = pid_edges[0, ~torch.isin(pid_edges[0], pid_edges[1])][0]
            track = [starting_node]
            for _ in range(N):
                next_node = pid_edges[1, pid_edges[0] == track[-1]][0]
                track.append(next_node)
            pts.append(event.pt[pid_mask].mode()[0])
            tracks.append(torch.stack(track))
        except:
            pass

    event.x = torch.stack([torch.stack([event[feat][track] for feat in node_features], dim=1).flatten() for track in tracks]).float()
    event.y = torch.stack(pts).unsqueeze(-1) / 1000. # Convert to GeV

def apply_log_targets(event):
    """
    Applies log to regression targets
    """

    event.y = torch.log(event.y)

def build_signal_edges(event, weighting_config, true_edges):
    signal_mask = torch.zeros_like(true_edges[0], dtype=torch.bool)
    
    for weight_spec in weighting_config:
        if not weight_spec["conditions"]["y"] or weight_spec["weight"] <= 0.:
            continue
        # Copy weight_spec but remove the y condition
        yless_weight_spec = weight_spec.copy()
        yless_weight_spec["conditions"] = weight_spec["conditions"].copy()
        yless_weight_spec["conditions"].pop("y")
        signal_mask |= get_weight_mask(event, true_edges, yless_weight_spec["conditions"])
        
    return true_edges[:, signal_mask]

def get_weight_mask(event, edges, weight_conditions, true_edges=None, truth_map=None):

    graph_mask = torch.ones_like(edges[0], dtype=torch.bool)

    for condition_key, condition_val in weight_conditions.items():
        assert condition_key in event.keys, f"Condition key {condition_key} not found in event keys {event.keys}"
        condition_lambda = get_condition_lambda(condition_key, condition_val)
        value_mask = condition_lambda(event)
        graph_mask &= map_value_to_edges(event, value_mask, edges, true_edges, truth_map)
        # graph_mask &= map_tensor_handler(value_mask, output_type="edge-like", num_nodes=event.x.shape[0], edge_index = )
        
    return graph_mask

def handle_weighting(event, weighting_config, pred_edges=None, truth=None, true_edges=None, truth_map=None):
    """
    Take the specification of the weighting and convert this into float values. The default is:
    - True edges have weight 1.0
    - Negative edges have weight 1.0

    The weighting_config can be used to change this behaviour. For example, we might up-weight target particles - that is edges that pass:
    - y == 1
    - primary == True
    - pt > 1 GeV
    - etc. As desired.

    We can also down-weight (i.e. mask) edges that are true, but not of interest. For example, we might mask:
    - y == 1
    - primary == False
    - pt < 1 GeV
    - etc. As desired.
    """
    
    if pred_edges is None:
        assert "edge_index" in event.keys, "If pred_edges is not provided, it must be in the event"
        pred_edges = event.edge_index

    if truth is None:
        assert "y" in event.keys, "If truth is not provided, it must be in the event"
        truth = event.y

    if true_edges is None:
        assert "track_edges" in event.keys, "If true_edges is not provided, it must be in the event"
        true_edges = event.track_edges

    if truth_map is None:
        assert "truth_map" in event.keys, "If truth_map is not provided, it must be in the event"
        truth_map = event.truth_map

    # Set the default value of weights, which is to mask (weight=0), which will be overwritten if specified in the config
    weights = torch.zeros_like(pred_edges[0], dtype=torch.float)
    weights[truth == 0] = 1.0 # Default to 1.0 for negative edges - can overwritten in config

    for weight_spec in weighting_config:
        weight_val = weight_spec["weight"]
        weights[get_weight_mask(event, pred_edges, weight_spec["conditions"], true_edges, truth_map)] = weight_val

    return weights



def get_condition_lambda(condition_key, condition_val):

    # Refactor the above switch case into a dictionary
    condition_dict = {
        "is": lambda event: event[condition_key] == condition_val,
        "is_not": lambda event: event[condition_key] != condition_val,
        "in": lambda event: torch.isin(event[condition_key], torch.tensor(condition_val[1], device=event[condition_key].device)),
        "not_in": lambda event: ~torch.isin(event[condition_key], torch.tensor(condition_val[1], device=event[condition_key].device)),
        "within": lambda event: (condition_val[0] <= event[condition_key].float()) & (event[condition_key].float() <= condition_val[1]),
        "not_within": lambda event: not ((condition_val[0] <= event[condition_key].float()) & (event[condition_key].float() <= condition_val[1])),
    }

    if isinstance(condition_val, bool):
        return lambda event: event[condition_key] == condition_val
    elif isinstance(condition_val, list) and not isinstance(condition_val[0], str):
        return lambda event: (condition_val[0] <= event[condition_key].float()) & (event[condition_key].float() <= condition_val[1])
    elif isinstance(condition_val, list):
        return condition_dict[condition_val[0]]
    else:
        raise ValueError(f"Condition {condition_val} not recognised")

def remap_from_mask(event, edge_mask):
    """ 
    Takes a mask applied to the edge_index tensor, and remaps the truth_map tensor indices to match.
    """

    truth_map_to_edges = torch.ones(event.edge_index.shape[1], dtype=torch.long) * -1
    truth_map_to_edges[event.truth_map[event.truth_map >= 0]] = torch.arange(event.truth_map.shape[0])[event.truth_map >= 0]
    truth_map_to_edges = truth_map_to_edges[edge_mask]

    new_map = torch.ones(event.truth_map.shape[0], dtype=torch.long) * -1
    new_map[truth_map_to_edges[truth_map_to_edges >= 0]] = torch.arange(truth_map_to_edges.shape[0])[truth_map_to_edges >= 0]
    event.truth_map = new_map.to(event.truth_map.device)

def build_edges(
    query: torch.Tensor,
    database: torch.Tensor, 
    indices: Optional[torch.Tensor] = None, 
    r_max: float = 1.0, 
    k_max: int = 10, 
    return_indices: bool = False, 
    backend: str = "FRNN"
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:

    # Type hint
    if backend == "FRNN" and FRNN_AVAILABLE:    
        # Compute edges
        dists, idxs, _, _ = frnn.frnn_grid_points(
            points1=query.unsqueeze(0),
            points2=database.unsqueeze(0),
            lengths1=None,
            lengths2=None,
            K=k_max,
            r=r_max,
            grid=None,
            return_nn=False,
            return_sorted=True,
        )      

        idxs: torch.Tensor = idxs.squeeze().int()
        ind = torch.arange(idxs.shape[0], device=query.device).repeat(idxs.shape[1], 1).T.int()
        positive_idxs = idxs >= 0
        edge_list = torch.stack([ind[positive_idxs], idxs[positive_idxs]]).long()
    else:
        edge_list = radius(database, query, r=r_max, max_num_neighbors=k_max)

    # Reset indices subset to correct global index
    if indices is not None:
        edge_list[0] = indices[edge_list[0]]

    # Remove self-loops
    edge_list = edge_list[:, edge_list[0] != edge_list[1]]

    return (edge_list, dists, idxs, ind) if (return_indices and backend=="FRNN") else edge_list


def graph_intersection(input_pred_graph, input_truth_graph, return_y_pred=True, return_y_truth=False, return_pred_to_truth=False, return_truth_to_pred=False, unique_pred=True, unique_truth=True):
    """
    An updated version of the graph intersection function, which is around 25x faster than the
    Scipy implementation (on GPU). Takes a prediction graph and a truth graph, assumed to have unique entries.
    If unique_pred or unique_truth is False, the function will first find the unique entries in the input graphs, and return the updated edge lists.
    """
    
    if not unique_pred:
        input_pred_graph = torch.unique(input_pred_graph, dim=1)
    if not unique_truth:
        input_truth_graph = torch.unique(input_truth_graph, dim=1)

    unique_edges, inverse = torch.unique(torch.cat([input_pred_graph, input_truth_graph], dim=1), dim=1, sorted=False, return_inverse=True, return_counts=False)

    inverse_pred_map = torch.ones_like(unique_edges[1]) * -1
    inverse_pred_map[inverse[:input_pred_graph.shape[1]]] = torch.arange(input_pred_graph.shape[1], device=input_pred_graph.device)
    
    inverse_truth_map = torch.ones_like(unique_edges[1]) * -1
    inverse_truth_map[inverse[input_pred_graph.shape[1]:]] = torch.arange(input_truth_graph.shape[1], device=input_truth_graph.device)

    pred_to_truth = inverse_truth_map[inverse][:input_pred_graph.shape[1]]
    truth_to_pred = inverse_pred_map[inverse][input_pred_graph.shape[1]:]

    return_tensors = []

    if not unique_pred:
        return_tensors.append(input_pred_graph)
    if not unique_truth:
        return_tensors.append(input_truth_graph)
    if return_y_pred:
        y_pred = pred_to_truth >= 0
        return_tensors.append(y_pred)
    if return_y_truth:
        y_truth = truth_to_pred >= 0
        return_tensors.append(y_truth)
    if return_pred_to_truth:        
        return_tensors.append(pred_to_truth)
    if return_truth_to_pred:
        return_tensors.append(truth_to_pred)

    return return_tensors if len(return_tensors) > 1 else return_tensors[0]

def map_value_to_edges(event, value_mask, edges, true_edges=None, truth_map=None):
    """
    Map the value mask to the graph. This is done by testing which dimension the value fits. 
    - If it is already equal to the graph size, nothing needs to be done
    - If it is equal to the track edges, it needs to be mapped to the graph edges
    - If it is equal to node list size, it needs to be mapped to the incoming/outgoing graph edges 
    """

    if edges is not None and edges.shape[1] in [value_mask.shape[0], 2 * value_mask.shape[0]]:
        # Value mask is already of shape (E) or (E/2)
        # print("Value mask is already of shape (E) or (E/2)")
        return map_edges_to_edges(value_mask, edges)
    elif true_edges is not None and true_edges.shape[1] in [value_mask.shape[0], 2 * value_mask.shape[0]]:
        # Value mask is of shape (T) or (T/2), that is directed or undirected respectively
        # print("Value mask is of shape (T) or (T/2), that is directed or undirected respectively")
        return map_tracks_to_edges(value_mask, edges, truth_map)
    elif value_mask.shape[0] == event.num_nodes:
        # Value mask is of shape (N)
        # print("Value mask is of shape (N)")
        return map_nodes_to_edges(value_mask, edges)
    else:
        # Unsure what shape value mask is, simply "ignore" it by returning a mask of all True
        # print("Unsure what shape value mask is, simply ignore it by returning a mask of all True")
        return torch.ones_like(edges[0], dtype=torch.bool)


def map_edges_to_edges(edges_mask, edges):

    if edges.shape[1] == 2 * edges_mask.shape[0]:
        edges_mask = torch.cat([edges_mask, edges_mask], dim=0)

    return edges_mask

def map_tracks_to_edges(track_mask, edges, truth_map):

    edges_mask = torch.zeros_like(edges[0], dtype=torch.bool, device=edges.device)

    if truth_map.shape[0] == 2 * track_mask.shape[0]: # Handle undirected case
        track_mask = torch.cat([track_mask, track_mask], dim=0)

    edges_mask[truth_map[truth_map >= 0]] = track_mask[truth_map >= 0]

    return edges_mask

def map_nodes_to_edges(node_mask, edges):

    return node_mask[edges].any(0)