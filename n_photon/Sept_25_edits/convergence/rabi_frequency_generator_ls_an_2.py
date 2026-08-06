import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from PhotonScatteringFuncs import *
import dill
import exp
from tqdm.notebook import tqdm
from itertools import product

class generator:
    def __init__(self, n = 0, f = 1, res = 1,  polarizations = 'impure', terms = 'basic'):
        
        self.n = n
        self.f = f
        self.res = res
        self.polarizations = polarizations
        self.terms = terms

        Ω06r, Ω16r, Ω17r, Ω26r, Ω27r, Ω28r, Ω37r, Ω38r, Ω39r, Ω48r, Ω49r, Ω59r = sp.symbols('Ω06r Ω16r Ω17r Ω26r Ω27r Ω28r Ω37r Ω38r Ω39r Ω48r Ω49r Ω59r')
        Ω06b, Ω16b, Ω17b, Ω26b, Ω27b, Ω28b, Ω37b, Ω38b, Ω39b, Ω48b, Ω49b, Ω59b = sp.symbols('Ω06b Ω16b Ω17b Ω26b Ω27b Ω28b Ω37b Ω38b Ω39b Ω48b Ω49b Ω59b')

        ω01, ω12, ω23, ω34, ω45 = sp.symbols('ω01 ω12 ω23 ω34 ω45')
        self.Δ = sp.symbols('Δ')
        self.ωr = sp.symbols('ωr')
        self.ω0 = sp.symbols('ω0')

        Ωr = sp.Matrix([
            [0   , 0   , 0   , 0   , 0   , 0   , Ω06r, 0   , 0   , 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , Ω16r, Ω17r, 0   , 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , Ω26r, Ω27r, Ω28r, 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω37r, Ω38r, Ω39r],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω48r, Ω49r],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω59r],
            [Ω06r, Ω16r, Ω26r, 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
            [0   , Ω17r, Ω27r, Ω37r, 0   , 0   , 0   , 0   , 0   , 0   ],
            [0   , 0   , Ω28r, Ω38r, Ω48r, 0   , 0   , 0   , 0   , 0   ],
            [0   , 0   , 0   , Ω39r, Ω49r, Ω59r, 0   , 0   , 0   , 0   ]])

        Ωb = sp.Matrix([
            [0   , 0   , 0   , 0   , 0   , 0   , Ω06b, 0   , 0   , 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , Ω16b, Ω17b, 0   , 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , Ω26b, Ω27b, Ω28b, 0   ],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω37b, Ω38b, Ω39b],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω48b, Ω49b],
            [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω59b],
            [Ω06b, Ω16b, Ω26b, 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
            [0   , Ω17b, Ω27b, Ω37b, 0   , 0   , 0   , 0   , 0   , 0   ],
            [0   , 0   , Ω28b, Ω38b, Ω48b, 0   , 0   , 0   , 0   , 0   ],
            [0   , 0   , 0   , Ω39b, Ω49b, Ω59b, 0   , 0   , 0   , 0   ]])
        
        self.Ωr = Ωr/2
        self.Ωb = Ωb/2
        
        if polarizations == 'pure':
            
            Ωr = sp.Matrix([
                [0   , 0   , 0   , 0   , 0   , 0   , Ω06r, 0   , 0   , 0   ],
                [0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω17r, 0   , 0   ],
                [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω28r, 0   ],
                [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω39r],
                [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
                [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , Ω59r   ],
                [Ω06r, 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
                [0   , Ω17r, 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
                [0   , 0   , Ω28r, 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
                [0   , 0   , 0   , Ω39r, 0   , Ω59r   , 0   , 0   , 0   , 0   ]])
            
            self.Ωr = Ωr/2
            
        self.inds = list(range(0,10))
        
        if self.terms == 'basic':
            self.Ωs = [self.Ωr, self.Ωb]

        self.state_energy_dict = {0:0, 1:ω01, 2:(ω01+ ω12), 3:(ω01+ ω12+ ω23), 4:(ω01+ ω12+ ω23+ ω34), 5:(ω01 + ω12 + ω23 + ω34 + ω45), 6:self.Δ, 7:self.Δ, 8:self.Δ, 9:self.Δ}

    def calc_beam_energy(self, Ωs, order):
        # calculate where beam energy is at each junction
        self.current_energy = np.array([])
        curr = 0
        #for i in range(int((order-2)/2)):
        for i in range(int((order)/2)):
            if Ωs[2*i] == Ωs[2*i+1]:
                curr = 0 + curr
            elif Ωs[2*i] == self.Ωr and Ωs[2*i+1] == self.Ωb:
                curr = curr -self.ωr
            elif Ωs[2*i] == self.Ωb and Ωs[2*i+1] == self.Ωr:
                curr = curr + self.ωr 
            else:
                self.final_energy = 1
                
            self.current_energy = np.append(self.current_energy, curr)
            self.final_energy = self.current_energy[-1] 
        return self.current_energy[:-1]  
        
    def calc_second_order(self, p):
        terms = []
        for Ω1 in self.Ωs:
            for Ω2 in self.Ωs:
                self.Ωs_terms = [Ω1, Ω2]
                for m in self.inds:
                    num = Ω1[self.n,m]*Ω2[m,self.f]
                    if p == 0:
                        if Ω1 == self.Ωr or Ω1 == self.Ωb:
                            den = self.Δ
                        if Ω1 == self.Ωrc or Ω1 == self.Ωbc:
                            den = self.Δc
                        if Ω1 == self.Ωrf or Ω1 == self.Ωbf:
                            den = self.Δf
                    if p == 1:
                        den = (self.Δ)**2
                    if p == 2:
                        den = (self.Δ)**3
                    if p == 3:
                        den = (self.Δ)**4    
                    if num != 0:
                        #print(self.Ωs_terms)
                        self.calc_beam_energy(self.Ωs_terms, 2)
                        if self.final_energy == -self.res*self.ωr:
                            terms.append(2*num/den)
        self.terms = np.array(terms)
        return
        
        
    def calc_fourth_order(self, p):
        terms = []
        self.track = []
        for Ω1 in self.Ωs:
            for Ω2 in self.Ωs:
                for Ω3 in self.Ωs:
                    for Ω4 in self.Ωs:
                        Ωs_terms = [Ω1, Ω2, Ω3, Ω4]
                        for k in self.inds:
                            for l in self.inds:
                                for m in self.inds:
                                    num = Ω1[self.n,m]* Ω2[m,l]* Ω3[l,k]* Ω4[k,self.f]
                                    Enm, Enl, Enk = self.get_denominator_4(Ωs_terms, l)
                                    if p == 0:
                                        den = Enm*Enl*Enk
                                    if p == 11:
                                        den = Enm**2*Enl*Enk
                                    if p == 12:
                                        den = Enm*Enl**2*Enk
                                    if p == 13:
                                        den = Enm*Enl*Enk**2
                                    if p == 21:
                                        den = (Enm**3)*Enl*Enk
                                    if p == 22:
                                        den = (Enm**2)*(Enl**2)*Enk
                                    if p == 23:
                                        den = Enm*(Enl**3)*Enk
                                    if p == 24:
                                        den = (Enm**2)*Enl*(Enk**2)
                                    if p == 25:
                                        den = Enm*(Enl**2)*(Enk**2)
                                    if p == 26:
                                        den = Enm*Enl*(Enk**3)                                    
                                    if p == 27:
                                        den = (Enm**2)*Enl*Enk
                                    if p == 28:
                                        den = Enm*(Enl**2)*Enk
                                    if p == 29:
                                        den = Enm*Enl*(Enk**2)
                                    if num != 0:
                                        if self.final_energy == -self.res*self.ωr and den != 0: 
                                            terms.append(2*num/den)
                                            self.track.append([2*Ω1[self.n,m], 2*Ω2[m,l], 2*Ω3[l,k], 2*Ω4[k,self.f]])
        self.terms = np.array(terms)
        return
    def calc_state_energy_4(self, l):
        # calculate where state energy is at each junction
        self.unshifted_energies = np.array([-self.ω0*float((l - self.n))])
        return(np.array([-self.state_energy_dict[l]]))
        # return np.array([-self.ω0*(l - self.n)])
    
    def get_denominator_4(self, Ωs, l):
        if (Ωs[0] == self.Ωr or Ωs[0] == self.Ωb) and (Ωs[1] == self.Ωr or Ωs[1] == self.Ωb):
            Enm = self.Δ    
        else:
            Enm = 0
            self.final_energy = 1
        
        if (Ωs[2] == self.Ωr or Ωs[2] == self.Ωb) and (Ωs[3] == self.Ωr or Ωs[3] == self.Ωb):
            Enk = self.Δ
        else:
            Enk = 0
            self.final_energy = 1
            
        Enl = self.calc_beam_energy(Ωs, 4)[0] - self.calc_state_energy_4(l)[0]
        for i in range(len(self.unshifted_energies)):
            if self.unshifted_energies[i] == self.current_energy[i]*((self.f - self.n)/self.res)*self.ω0/self.ωr:
                Enl = 0
        return Enm, Enl, Enk        
    
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        