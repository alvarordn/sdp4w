# Importing required libraries
import numpy as np
import cvxpy as cp
import time


class grid:
    def __init__(self, nodes, lines, pros):
        self.nodes = self.add_nodes(nodes)
        self.lines = self.add_lines(lines, self.nodes)
        self.pros  = self.add_pros(pros, self.nodes)

    def add_nodes(self, nodes):
        nodes_dict = dict()
        for idx, item in enumerate(nodes):
            if 'slack' in item.keys():
                nodes_dict[item['name']] = node(idx, item['name'], item['slack'], item['v'])
            else:
                nodes_dict[item['name']] = node(idx, item['name'], False, None)
        return nodes_dict

    def add_lines(self, lines, nodes):
        lines_dict = dict()
        for idx, item in enumerate(lines):
            key = item['From'] + '-' + item['To']
            lines_dict[key] = line(idx, item['From'], item['To'],
                                   item['r'], item['x'], item['length'], nodes)
        return lines_dict

    def add_pros(self, pros, nodes):
        pros_dict = dict()
        for idx, item in enumerate(pros):
            if 'sens' in item.keys():
                key = 'sens-' + item['Node']
            else:
                key = item['Node']
            pros_dict[key] = prosumer(idx, item['Node'], item['p'], item['q'], nodes)
        return pros_dict

    def solve(self, solver='MOSEK', verbose=False, tol = 1e-3):
        
        P = np.array([[1, 0, 0, -1],
                      [0, 1, 0, -1],
                      [0, 0, 1, -1],
                      [0, 0, 0,  1]])
        
        # Escalamos a por unidad
        slack_name = next(n for n, nd in self.nodes.items() if nd.slack)
        V_base = 400.0 / np.sqrt(3)
        Z_mag  = np.mean([np.abs(np.diag(ln.Z)).mean() for ln in self.lines.values()])
        Z_base = Z_mag
        S_base = V_base ** 2 / Z_base
 
        # Variables CVXPY (en pu) 
        W = {n: cp.Variable((4, 4), hermitian=True, name=f'W_{n}')
             for n in self.nodes}
        M = {}
        for lname in self.lines:
            p, n = lname.split('-')
            M[(p, n)] = cp.Variable((4, 4), complex=True, name=f'M_{p}_{n}')
 
        v = {n: cp.Variable((4, 1), complex=True, name=f'v_{n}')
             for n in self.nodes}
        
        constraints = []
 
        v0_pu    = self.nodes[slack_name].U_ref / V_base
        W0_fixed = np.outer(v0_pu, v0_pu.conj())
        constraints.append(W[slack_name] == W0_fixed)
        constraints.append(v[slack_name] == v0_pu.reshape(4, 1))
 
        
        for lname in self.lines:
            node_A, node_B = lname.split('-')
            Wi  = W[node_A]
            Wj  = W[node_B]
            Mij = M[(node_A, node_B)]
            block = cp.bmat([
                [Wi,        Mij.H,      v[node_A]],
                [Mij,       Wj,         v[node_B]],
                [v[node_A].H, v[node_B].H, np.array([[1.0]])]
            ])
            constraints.append(block >> 0)
 
        for nname in self.nodes:
            if self.nodes[nname].slack:
                continue
 
            nd    = self.nodes[nname]
            Wn    = W[nname]
            S_net = cp.Constant(np.zeros(4, dtype=complex))
 
            for ln in nd.lines:
                from_name = ln.nodes[0].name
                to_name   = ln.nodes[1].name
                Y_pu      = np.linalg.inv(ln.Z.astype(complex) / Z_base)
 
                if from_name == nname:
                    # Rama SALIENTE: potencia que sale del nodo
                    Mij  = M[(from_name, to_name)]
                    expr = Y_pu @ (Wn - Mij) @ P.T    
 
                else:
                    Mij      = M[(from_name, to_name)]
                    W_parent = W[from_name]
                    expr     = Y_pu @ (Wn - Mij.H) @ P.T  
 
                S_branch = []
                for phi in range(4):
                    e      = np.zeros((4, 1), dtype=complex)
                    e[phi] = 1.0
                    elem   = e.T @ expr @ e   
                    S_branch.append(
                        cp.reshape(cp.real(elem) - 1j * cp.imag(elem), (1,), order='F')
                        )
                S_net = S_net + cp.hstack(S_branch)
 
            s_inj = np.zeros(4, dtype=complex)
            for pro in nd.pros:
                for phi in range(3):
                    s_inj[phi] -= (pro.p[phi] + 1j * pro.q[phi]) / S_base
 
            balance = S_net + s_inj
            constraints.append(cp.real(balance[:3]) == 0)
            constraints.append(cp.imag(balance[:3]) == 0)
 
        for nname in self.nodes:
            if self.nodes[nname].slack:
                continue
            nd = self.nodes[nname]
            ones = np.ones((1, 4), dtype=complex)
            I_sum = 0
        
            for ln in nd.lines:
                from_name = ln.nodes[0].name
                to_name   = ln.nodes[1].name
                Y_pu = np.linalg.inv(ln.Z.astype(complex) / Z_base)
                if from_name == nname:   # outgoing
                    I_sum += ones @ Y_pu @ (v[nname] - v[to_name])
                else:                    # incoming
                    I_sum -= ones @ Y_pu @ (v[from_name] - v[nname])
        
            constraints.append(cp.real(I_sum) == 0)
            constraints.append(cp.imag(I_sum) == 0)
            
        total_loss = 0
        for lname in self.lines:
            node_A, node_B = lname.split('-')
            Wi  = W[node_A]
            Wj  = W[node_B]
            Mij = M[(node_A, node_B)]
            Z   = self.lines[lname].Z.astype(complex) / Z_base
            Y   = np.linalg.inv(Z)
            L   = Y @ (Wi - Mij - Mij.H + Wj) @ Y.conj().T
            total_loss += cp.real(cp.trace(Z @ L))
 
        prob = cp.Problem(cp.Minimize(total_loss*1e3), constraints)
        solver_map = {'MOSEK': cp.MOSEK, 'CLARABEL': cp.CLARABEL, 'SCS': cp.SCS}
        
        
        mosek_params = {
            "MSK_DPAR_INTPNT_CO_TOL_PFEAS":   tol,   
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS":   tol,   
            "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": tol,   
            "MSK_DPAR_INTPNT_CO_TOL_MU_RED":  tol,   
            "MSK_DPAR_INTPNT_CO_TOL_INFEAS":  tol,   
        }

        t0 = time.perf_counter()
        prob.solve(
            solver=solver_map.get(solver.upper(), cp.MOSEK),
            mosek_params=mosek_params,
            verbose=verbose,
        )
        t1 = time.perf_counter()
                
        print(f'\tsdp: {prob.status}')
        if prob.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(f'SDP error. State: {prob.status}')
     
        for n in self.nodes:
            W_num = np.array(W[n].value, dtype=complex)
            self.nodes[n].W = W_num * (V_base ** 2)
        for lname in self.lines:
            node_A, node_B = lname.split('-')
            M_num = np.array(M[(node_A, node_B)].value, dtype=complex)
            self.lines[lname].M = M_num * (V_base ** 2)
 
        slack_name = next(name for name, nd in self.nodes.items() if nd.slack)
        eigvals, eigvecs = np.linalg.eigh(self.nodes[slack_name].W)
        self.nodes[slack_name].U = eigvecs[:, -1] * np.sqrt(max(eigvals[-1], 0.0))
            
        for line in self.lines:
            M = self.lines[line].M
            vk = self.lines[line].nodes[0].U
            self.lines[line].nodes[1].U = (M @ vk) / np.linalg.norm(vk)**2
 
        for ln in self.lines.values():
            ln.compute_I()
 
        for nd in self.nodes.values():
            if nd.slack:
                I_node = np.zeros(4, dtype=complex)
                for ln in nd.lines:
                    if ln.nodes[0] == nd:
                        I_node += ln.i
                    else:
                        I_node -= ln.i
                nd.i = I_node
            else:
                # I^φ = conj(S^φ / V^φ_{fn}),  In = -(Ia+Ib+Ic)
                I_load = np.zeros(4, dtype=complex)
                for pro in nd.pros:
                    for phi in range(3):
                        V_fn = nd.U[phi] - nd.U[3]
                        if abs(V_fn) > 1e-9:
                            I_load[phi] += np.conj(
                                (pro.p[phi] + 1j * pro.q[phi]) / V_fn)
                I_load[3] = -np.sum(I_load[:3])
                nd.i = I_load
 
        return np.array([node.U for node in self.nodes.values()]).flatten(), t1-t0



    def check(self):
        res_nodes = []
        print('checking nodes ...')
        for node in self.nodes.values():
            res_nodes += list(node.check())
        print(np.round(np.abs(res_nodes),4))
        res_lines = []
        print('checking lines ...')
        for line in self.lines.values():
            res_lines += list(line.check())
        print(np.round(np.abs(res_lines),4))
        return res_nodes, res_lines

    def report(self):
        print(f"\n{'Node':<15} | {'Wire':<5} | {'Mag [V]':<15} | {'Ang [deg]':<10}")
        print("-" * 70)
        phases = ['A-N', 'B-N', 'C-N', 'N']
        for node in self.nodes.values():
            for i in range(4):
                if i < 3:
                    magnitude = np.abs(node.U[i] - node.U[3])
                    angle     = np.angle(node.U[i] - node.U[3], deg=True)
                else:
                    magnitude = np.abs(node.U[i])
                    angle     = np.angle(node.U[i], deg=True)
                name_display = node.name if i == 0 else ""
                print(f"{name_display:<15} | {phases[i]:<5} | {magnitude:>15.2f} | {angle:>10.2f}")
            print("-" * 70)
        print('\n\n')
        print(f"{'Node':<15} | {'Ia [A]':<12} | {'Ib [A]':<12} | {'Ic [A]':<12} | {'In [A]':<12}")
        print("-" * 75)
        for node in self.nodes.values():
            i_mag = np.abs(node.i)
            print(f"{node.name:<15} | {i_mag[0]:>12.2f} | {i_mag[1]:>12.2f} | {i_mag[2]:>12.2f} | {i_mag[3]:>12.2f}")
        print('\n\n')
        print(f"{'Line':<15} | {'Ia [A]':<12} | {'Ib [A]':<12} | {'Ic [A]':<12} | {'In [A]':<12}")
        print("-" * 75)
        for line in self.lines.values():
            line_i_mag = np.abs(line.i)
            print(f"{line.name:<15} | {line_i_mag[0]:>12.2f} | {line_i_mag[1]:>12.2f} | {line_i_mag[2]:>12.2f} | {line_i_mag[3]:>12.2f}")
        print("-" * 75 + "\n")


class node:
    def __init__(self, idx, name, slack, v):
        self.ref   = idx
        self.name  = name
        self.slack = slack
        if slack:
            self.U_ref = v
        self.U     = np.zeros(4, dtype=complex)   # se rellena en solve()
        self.i     = np.zeros(4, dtype=complex)   # se rellena en solve()
        self.lines = []
        self.pros  = []

    def check(self):
        if self.slack:
            return self.U - self.U_ref
        else:
            I_agg = np.zeros(4, dtype=complex)
            I_agg += self.i
            for line in self.lines:
                if line.nodes[0] == self:
                    I_agg -= line.i
                else:
                    I_agg += line.i
            return I_agg


class line:
    def __init__(self, ref, From, To, r, x, length, nodes_dict):
        self.ref  = ref
        R         = np.array(r) * length
        X         = np.array(x) * length
        self.Z    = R + X * 1j
        self.Y    = np.linalg.inv(self.Z)
        self.G, self.B = np.real(self.Y), -np.imag(self.Y)
        self.nodes = [
            next(nodes_dict[k] for k in nodes_dict if k == From),
            next(nodes_dict[k] for k in nodes_dict if k == To),
        ]
        self.nodes[0].lines.append(self)
        self.nodes[1].lines.append(self)
        self.name = self.nodes[0].name + '-' + self.nodes[1].name
        self.i    = np.zeros(4, dtype=complex)    # se rellena en solve()

    def compute_I(self):
        self.i = self.Y @ (self.nodes[0].U - self.nodes[1].U)

    def check(self):
        return self.Y @ (self.nodes[0].U - self.nodes[1].U) - self.i


class prosumer:
    def __init__(self, ref, node_name, p, q, nodes_dict):
        self.ref  = ref
        self.p    = np.array(p, dtype=float)
        self.q    = np.array(q, dtype=float)
        self.node = next(nodes_dict[k] for k in nodes_dict if k == node_name)
        self.node.pros.append(self)


