# Importing required libraries
import numpy as np
from scipy.optimize import root
from scipy.linalg import block_diag
import time

class grid:
    def __init__(self, nodes, lines, pros):
        self.nodes = self.add_nodes(nodes)                                      
        self.lines = self.add_lines(lines, self.nodes)  
        self.pros = self.add_pros(pros, self.nodes)  
        self.pf = pf_Y(self)
                
    def add_nodes(self, nodes):
        nodes_dict = dict()        
        for idx, item in enumerate(nodes):
            if 'slack' in item.keys():
                nodes_dict.update({item['name']: node(idx, item['name'], item['slack'], item['v'])})
            else:
                nodes_dict.update({item['name']: node(idx, item['name'], False, None)})
        return nodes_dict
        
    def add_lines(self, lines, nodes):
        lines_dict = dict()
        for idx, item in enumerate(lines):
            lines_dict.update({item['From'] + '-' +item['To']: line(idx, item['From'], item['To'], item['r'], item['x'], item['length'], nodes)})
        return lines_dict
        
    def add_pros(self, pros, nodes):
        pros_dict = dict()
        for idx, item in enumerate(pros):
            if 'sens' in item.keys():
                pros_dict.update({'sens-' + item['Node']: prosumer(idx, item['Node'], item['p'], item['q'], nodes)})
            else:
                pros_dict.update({item['Node']: prosumer(idx, item['Node'], item['p'], item['q'], nodes)})
        return pros_dict
        
    def update_pros(self, pros, nodes):
        for idx, item in enumerate(pros):
            if 'sens' in item.keys():
                self.pros.update({'sens-' + item['Node']: prosumer(idx, item['Node'], item['p'], item['q'], nodes)})
            elif 'pvs' in item.keys():
                self.pros.update({'pvs-' + item['Node']: prosumer(idx, item['Node'], item['p'], item['q'], nodes)})
            else:
                self.pros.update({item['Node']: prosumer(idx, item['Node'], item['p'], item['q'], nodes)})
        return self.pros
        
    
    def check(self):
        res_nodes = []
        for node in self.nodes.values():
            res_nodes += list(node.check())
        res_lines = []
        for line in self.lines.values():
            res_lines += list(line.check())
        return res_nodes, res_lines
    
    def report(self):
        print(f"\n{'Node':<15} | {'Wire':<5} | {'Mag [V]':<15} | {'Ang [deg]':<10}")
        print("-" * 70)
        phases = ['A-N', 'B-N', 'C-N', 'N']
        for node in self.nodes.values():
            for i in range(4):
                if i < 3:
                    magnitude = np.abs(node.U[i]-node.U[3])
                    angle = np.angle(node.U[i]-node.U[3], deg=True)
                else:
                    magnitude = np.abs(node.U[i])
                    angle = np.angle(node.U[i], deg=True)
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
        print("-"*75 + "\n")
        
    
        
    def compute_Y(self):
        num_nodes = len(self.nodes)
        num_lines = len(self.lines)
        self.A = np.zeros((num_nodes*4, num_lines*4))
        
        Y_vals = []        
        for idx, line in enumerate(self.lines.values()):
            from_node = line.nodes[0].ref 
            to_node = line.nodes[1].ref             
            self.A[from_node*4:from_node*4+4, idx*4:idx*4+4] = np.eye(4)
            self.A[to_node*4:to_node*4+4, idx*4:idx*4+4] = - np.eye(4)
            Y_vals.append(line.Y)            
        Y_branch = block_diag(*Y_vals)
        
        self.Ybus = self.A @ Y_branch @ self.A.T        
        return self.Ybus
        
class node:
    def __init__(self, idx, name, slack, v):
        self.ref = idx   
        self.name = name
        self.slack = slack     
        if slack:
            self.U_ref = v            
        self.lines = list()
        self.pros = []
    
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
        self.ref = ref     
        R = r*length
        X = x*length
        self.Z = R + X*1j
        self.Y = np.linalg.inv(self.Z)
        self.G, self.B = np.real(self.Y), -np.imag(self.Y)
        self.nodes = [next((nodes_dict[item] for item in nodes_dict if item == From), None), 
                      next((nodes_dict[item] for item in nodes_dict if item == To), None)]   
        self.nodes[0].lines.append(self)
        self.nodes[1].lines.append(self)
        self.name = self.nodes[0].name + '-' + self.nodes[1].name
        
    def compute_I(self):
        self.i = (self.nodes[0].U - self.nodes[1].U) @ self.Y
        
    def compute_PQ(self):
        self.p = np.real(self.nodes[0].U*np.conj(self.I))
        self.q = np.imag(self.nodes[0].U*np.conj(self.I))
        
    def check(self):
        return (self.nodes[0].U - self.nodes[1].U) @ self.Y - self.i
            
  
class prosumer:
    def __init__(self, ref, node_name, p, q, nodes_dict):
        self.ref = ref
        self.p = p
        self.q = q        
        self.node = next((nodes_dict[item] for item in nodes_dict if item == node_name), None)
        self.node.pros.append(self)
        
         
class pf_Y:
    def __init__(self, net):
        self.net = net
        self.Y = self.net.compute_Y()
        self.p = np.array([sum(np.array(pro.p) for pro in node.pros) if node.pros else np.array([0, 0, 0]) for node in self.net.nodes.values()]).flatten()
        self.q = np.array([sum(np.array(pro.q) for pro in node.pros) if node.pros else np.array([0, 0, 0]) for node in self.net.nodes.values()]).flatten()
  
    def compute_i(self, u):
        i = self.Y @ u
        return i
    
    def compute_iabc(self, i):
        iabc = [val for idx, val in enumerate(i) if (idx + 1) % 4 != 0]
        return iabc
    
    def compute_ineu(self, i):
        ineu = [val for idx, val in enumerate(i) if (idx + 1) % 4 == 0]
        return ineu
    
    def compute_ufn(self, u):
        ufn = [u[idx + jdx] - u[idx + 3] for idx in range(0, len(u), 4) for jdx in range(3)]
        return ufn
    
    def solve(self, verbose=True, tol = 1e-3):
        self.p = np.array([sum(np.array(pro.p) for pro in node.pros) if node.pros else np.array([0, 0, 0]) for node in self.net.nodes.values()]).flatten()
        self.q = np.array([sum(np.array(pro.q) for pro in node.pros) if node.pros else np.array([0, 0, 0]) for node in self.net.nodes.values()]).flatten()
  
        slack_node = next(n for n in self.net.nodes.values() if n.slack)
        self.u_ref = slack_node.U_ref
        x0 = [val for z in slack_node.U_ref for val in (z.real, z.imag)]*len(self.net.nodes)        
        
        t0 = time.perf_counter()
        sol = root(self.test_x, 
                   x0, 
                   method='lm',
                   options={'xtol': tol, 'ftol': tol, 'maxiter': 2000})  
        t1 = time.perf_counter()
        
        if verbose:
            print(f'\tpf: {sol.success}')       
            
        self.assign_x(sol.x)
        self.compute_I()
        
        return np.array([node.U for node in self.net.nodes.values()]).flatten(), t1-t0
    
    def assign_x(self, x):        
        for node in self.net.nodes.values():
            idx = node.ref * 8
            node.U = np.array([complex(x[idx + jdx], x[idx + jdx + 1]) for jdx in range(0, 8, 2)])        
    
    def compute_I(self):
        for line in self.net.lines.values():
            delta_U = line.nodes[0].U - line.nodes[1].U
            line.i = np.linalg.solve(line.Z, delta_U) 

        for node in self.net.nodes.values():
            i_node = np.zeros(4, dtype=complex)
            for p in node.pros:
                S_abc = np.array([complex(p.p[idx], p.q[idx]) for idx in range(3)])
                for idx in range(3):
                    u_diff = node.U[idx] - node.U[3]                    
                    i_ph = np.conj(S_abc[idx] / u_diff)
                    i_node[idx] += i_ph
                    i_node[3] -= i_ph             
            node.i = i_node
            
    def test_x(self, x):
        u = np.array([complex(x[k], x[k+1]) for k in range(0, len(x), 2)]).flatten()
        ufn = self.compute_ufn(u)
        i = self.compute_i(u)
        iabc = self.compute_iabc(i)
        ineu = self.compute_ineu(i)
        s = ufn*np.conj(iabc)
        p, q = np.real(s), np.imag(s)
        
        sum_iabc = np.array([np.sum(iabc[idj : idj + 3]) for idj in range(0, len(iabc), 3)])        
        
        return np.concatenate((
                    np.array([np.array([np.real(item), np.imag(item)]) for item in u[:4] - self.u_ref]).flatten(),
                    p[3:] - self.p[3:], 
                    q[3:] - self.q[3:],
                    np.array([np.array([np.real(item), np.imag(item)]) for item in sum_iabc[1:] + ineu[1:]]).flatten()
                       ))
      
     


        
        
        
    