import os
import json
import numpy as np
import lib_SDP
import lib_NLS


DATA_DIR  = 'data/networks'           
V_BASE_LL = 400.0                     
V_BASE_LN = V_BASE_LL / np.sqrt(3)   


Un = V_BASE_LN * np.array([
    complex(np.cos(0),              np.sin(0)),
    complex(np.cos(-2*np.pi/3),     np.sin(-2*np.pi/3)),
    complex(np.cos(+2*np.pi/3),     np.sin(+2*np.pi/3)),
    0.0 + 0j,
])


def load_network(json_path: str):
    
    with open(json_path) as f:
        data = json.load(f)

    Nodes = []
    slack_name = None
    for node in data['nodes']:
        if node['slack']:
            slack_name = node['id']
            Nodes.append({'name': node['id'], 'slack': True, 'v': Un})
        else:
            Nodes.append({'name': node['id']})

    Lines = []
    for ln in data['lines']:
        r = np.array(ln['Z']['real'])   # Ohm/km,  shape (4,4)
        x = np.array(ln['Z']['imag'])   # Ohm/km,  shape (4,4)
        Lines.append({
            'From':   ln['from'],
            'To':     ln['to'],
            'length': ln['length_m']/1000,  
            'r': r,
            'x': x,
        })

    phase_idx = {'a': 0, 'b': 1, 'c': 2}
    pros_dict: dict[str, dict] = {}

    for pw in data['powers']:
        nid  = pw['node']
        phi  = pw['phase']
        p_w  = pw['P_W']
        q_w  = pw['Q_VAR']
        if nid not in pros_dict:
            pros_dict[nid] = {'p': [0.0, 0.0, 0.0], 'q': [0.0, 0.0, 0.0]}
        pros_dict[nid]['p'][phase_idx[phi]] = p_w
        pros_dict[nid]['q'][phase_idx[phi]] = q_w

    Pros = [
        {'Node': nid, 'p': v['p'], 'q': v['q']}
        for nid, v in pros_dict.items()
    ]

    return Nodes, Lines, Pros


TOLERANCE = 1e-8

# Reading name of the json files
json_files = sorted([
    f for f in os.listdir(DATA_DIR)
    if f.startswith('network_') and f.endswith('.json')
])

max_ratios = {}
# Selecting the json file and constructing the path to the file
for fname in json_files:
    print('Network ' + fname)
    path   = os.path.join(DATA_DIR, fname)
    
    # Extracting network information
    Nodes, Lines, Pros = load_network(path)
    n_nodes = len(Nodes)
    n_lines = len(Lines)
    
    # NLS solver 
    net_nls = lib_NLS.grid(Nodes, Lines, Pros)
    v_nls, t_nls   = net_nls.pf.solve(tol = TOLERANCE)   
    
    # SDP solver 
    net_sdp = lib_SDP.grid(Nodes, Lines, Pros)
    v_sdp, t_sdp   = net_sdp.solve(tol = TOLERANCE)   
    
    # Residual 
    residual = np.max(np.abs(v_sdp - v_nls))
    print(f'\tMax. residual: {residual}')
    print('')
    
    # Computing ratios
    ratios = []
    for node_id, node in net_sdp.nodes.items():
        W = node.W  
        eigvals = np.linalg.eigvalsh(W)  
        eigvals = eigvals[::-1]  
        if eigvals[0] > 1e-10:  
            ratio = eigvals[1] / eigvals[0]
            ratios.append(ratio)
    max_ratios[fname] = np.max(ratios)
    print(f"{fname}: max λ₂/λ₁ = {max_ratios[fname]:.2e}")

    
    
    
    