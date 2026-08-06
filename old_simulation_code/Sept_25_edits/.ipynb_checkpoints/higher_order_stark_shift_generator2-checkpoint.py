# -*- coding: utf-8 -*-
"""
Created on Mon Oct 13 09:31:45 2025

@author: ions
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from PhotonScatteringFuncs import *
import dill
import exp

Ω06r, Ω16r, Ω17r, Ω26r, Ω27r, Ω28r, Ω37r, Ω38r, Ω39r, Ω48r, Ω49r, Ω59r = sp.symbols('Ω06r Ω16r Ω17r Ω26r Ω27r Ω28r Ω37r Ω38r Ω39r Ω48r Ω49r Ω59r')
Ω06b, Ω16b, Ω17b, Ω26b, Ω27b, Ω28b, Ω37b, Ω38b, Ω39b, Ω48b, Ω49b, Ω59b = sp.symbols('Ω06b Ω16b Ω17b Ω26b Ω27b Ω28b Ω37b Ω38b Ω39b Ω48b Ω49b Ω59b')
Δ = sp.symbols('Δ')
ωr = sp.symbols('ωr')
ω0 = sp.symbols('ω0')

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

# Ωb = sp.Matrix([
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ],
#     [0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   , 0   ]])


Ωr = Ωr/2
Ωb = Ωb/2


def calculate_light_shifts(n, order):
    # n the state, l the order
    count = 0
    
    terms = []
    
    def calc_beam_energy(Ωs):
        # calculate where beam energy is at each junction
        current_energy = np.array([])
        curr = 0
        for i in range(int((order-2)/2)):
            if Ωs[2*i] == Ωs[2*i+1]:
                curr = 0 + curr
            if Ωs[2*i] == Ωr and Ωs[2*i+1] == Ωb:
                curr = curr -ωr
            if Ωs[2*i] == Ωb and Ωs[2*i+1] == Ωr:
                curr = curr + ωr 
            current_energy = np.append(current_energy, curr)
        return current_energy

    def calc_state_energy_4(n, l):
        # calculate where state energy is at each junction
        return np.array([-ω0*(l - n)])
    def get_denominator_4(Ωs, n, l):
        Enm = Δ
        Enj = Δ
        Enl = calc_beam_energy(Ωs)[0] - calc_state_energy_4(n, l)[0]
        return Enm, Enl, Enj

    def calc_state_energy_6(n, l, o):
        # calculate where state energy is at each junction
        return np.array([-ω0*(l - n), -ω0*(o - n)])
    def get_denominator_6(Ωs, n, l, o):
        Enm = Δ
        Enj = Δ
        Enp = Δ

        Enl = calc_beam_energy(Ωs)[0] - calc_state_energy_6(n, l, o)[0]
        Eno = calc_beam_energy(Ωs)[1] - calc_state_energy_6(n, l, o)[1]
        return Enm*Enl*Enj*Eno*Enp

    def calc_state_energy_8(n, l, o, q):
        # calculate where state energy is at each junction
        return np.array([-ω0*(l - n), -ω0*(o - n), -ω0*(q - n)])
    def get_denominator_8(Ωs, n, l, o, q):
        Enm = Δ
        Enj = Δ
        Enp = Δ
        Enr = Δ

        Enl = calc_beam_energy(Ωs)[0] - calc_state_energy_8(n, l, o, q)[0]
        Eno = calc_beam_energy(Ωs)[1] - calc_state_energy_8(n, l, o, q)[1]
        Enq = calc_beam_energy(Ωs)[2] - calc_state_energy_8(n, l, o, q)[2]
        return Enm*Enl*Enj*Eno*Enp*Enq*Enr
    
    inds = list(range(0,10))
    inds.remove(n)
    Ωs = [Ωr, Ωb]

    shift = 0

    if order == 2:
        for Ω1 in Ωs:
            for j in inds:
                num = Ω1[n,j]**2
                den = -Δ
                shift = shift + num/den

    if order == 4:
        for Ω1 in Ωs:
            for Ω2 in Ωs:
                for Ω3 in Ωs:
                    for Ω4 in Ωs:
                        Ωs_terms = [Ω1, Ω2, Ω3, Ω4]
                        
                        for j in inds:
                            for l in inds:
                                for m in inds:
                                    num1 = Ω1[n,m]* Ω2[m,l]* Ω3[l,j]* Ω4[j,n]
                                    num2 = (Ω1[n,j]**2)*(Ω2[n,m]**2)
                                    Enm, Enl, Enj = get_denominator_4(Ωs_terms, n, l)
                                    den1 = Enm*Enl*Enj
                                    den2 = Enj*(Enm**2)
                                    shift = shift + num1/den1   
                                    
    if order == 6:
        for Ω1 in Ωs:
            for Ω2 in Ωs:
                for Ω3 in Ωs:
                    for Ω4 in Ωs:
                        for Ω5 in Ωs:
                            for Ω6 in Ωs:
                                Ωs_terms = [Ω1, Ω2, Ω3, Ω4, Ω5, Ω6]
                                for j in inds:
                                    for l in inds:
                                        for m in inds:
                                            for o in inds:
                                                for p in inds:
                                                    num = Ω1[n,m]* Ω2[m,l]* Ω3[l,j]* Ω4[j,o]* Ω5[o,p]* Ω6[p,n]
                                                    den = get_denominator_6(Ωs_terms, n, l, o)
                                                    shift = shift + num/den  
                                                    
    if order == 8:
        for Ω1 in Ωs:
            #print('a')
            for Ω2 in Ωs:
                #print('b')
                for Ω3 in Ωs:
                    #print('c')
                    for Ω4 in Ωs:
                        #print('d')
                        for Ω5 in Ωs:
                            #print('e')
                            for Ω6 in Ωs:
                                #print('f')
                                for Ω7 in Ωs:
                                    #print('g')
                                    for Ω8 in Ωs:
                                        #print('h')
                                        print(str(np.round(count*100/256, 3)) + '%')
                                        count += 1
                                        Ωs_terms = [Ω1, Ω2, Ω3, Ω4, Ω5, Ω6, Ω7, Ω8]
                                        for j in inds:
                                            for l in inds:
                                                if Ω3[l,j] != 0:
                                                    for m in inds:
                                                        if Ω2[m,l] != 0:
                                                            for o in inds:
                                                                if Ω4[j,o] != 0:
                                                                    for p in inds:
                                                                        if Ω5[o,p] != 0:
                                                                            for q in inds:
                                                                                if Ω6[p,q] != 0:
                                                                                    for r in inds:
                                                                                        if Ω7[q,r] != 0 and Ω8[r,n] != 0:
                                                                                            num = Ω1[n,m]* Ω2[m,l]* Ω3[l,j]* Ω4[j,o]* Ω5[o,p]* Ω6[p,q]* Ω7[q,r]* Ω8[r,n]
                                                                                            den = get_denominator_8(Ωs_terms, n, l, o, q)
                                                                                            #shift = shift + num/den
                                                                                            terms.append(num/den)
                                                                                            
                                                                                            
                                                                                            

                                    
    #shift = " + ".join([str(term) for term in terms])
    return terms


shift = calculate_light_shifts(3,8)

np.save("\\Users\\Gregory\\multi_photon_simulations\\n_photon\\Sept_25_edits\\higher_order_stark_shifts\\38.npy", shift)  


with open("\\Users\\Gregory\\multi_photon_simulations\\n_photon\\Sept_25_edits\\higher_order_stark_shifts\\38.txt", "w", encoding="utf-8") as f:
    f.write(shift)



