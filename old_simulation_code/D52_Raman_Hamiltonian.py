# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 16:03:37 2025

@author: ions
"""

def hamiltonian(self):
    "Create normalization matrix elements mu"
    mu_D52 = mu(3/2,5/2,1,2);
    mu_D32 = mu(3/2,3/2,1,2);
    mu_S12 = mu(3/2,1/2,1,0);
    
    "Create matrix dictionaries for D5/2 transitions to P3/2"
    Ca40_mat_dict_D52 = construct_mat_dict_fine_structure(3/2,5/2,1,2,mu_D52);
    
    Ω06CG = Ca40_mat_dict_D52['5/2->3/2']
    Ω16CG = Ca40_mat_dict_D52['3/2->3/2']
    Ω26CG = Ca40_mat_dict_D52['1/2->3/2']
    
    Ω17CG = Ca40_mat_dict_D52['3/2->1/2']
    Ω27CG = Ca40_mat_dict_D52['1/2->1/2']
    Ω37CG = Ca40_mat_dict_D52['-1/2->1/2']
    
    Ω28CG = Ca40_mat_dict_D52['1/2->-1/2']
    Ω38CG = Ca40_mat_dict_D52['-1/2->-1/2']
    Ω48CG = Ca40_mat_dict_D52['-3/2->-1/2']
    
    Ω39CG = Ca40_mat_dict_D52['-1/2->-3/2']
    Ω49CG = Ca40_mat_dict_D52['-3/2->-3/2']
    Ω59CG = Ca40_mat_dict_D52['-5/2->-3/2']

    self.args = {'ω':self.ω, 'ω0':self.ω0}
    
    # Calibrate the beam intensities from ancillary experiments
    P=abs(2*np.pi*self.Δ/(Ω06CG*Ω16CG*self.t_pi))
    Pr_sm = (abs(4*self.Δ*(self.ω0 - self.ω0_ls)/((Ω06CG**2)-(Ω17CG**2)))**.5)
    Pb_pi = (P/Pr_sm)
    
    Pr = Pr_sm/(1-self.rpi-self.rsp)
    Pr_pi = Pr*self.rpi
    Pr_sp = Pr*self.rsp
    
    Pb = Pb_pi/self.bpi
    Pb_sm = Pb*(1-self.bpi-self.bsp)
    Pb_sp = Pb*self.bsp
    
    # single beam Rabi frequencies
    Ω06r = Ω06CG*Pr_sm
    Ω06b = Ω06CG*Pb_sm
    Ω16b = Ω16CG*Pb_pi
    Ω16r = Ω16CG*Pr_pi
    Ω26r = Ω26CG*Pr_sp
    Ω26b = Ω26CG*Pb_sp
    
    Ω17r = Ω17CG*Pr_sm
    Ω17b = Ω17CG*Pb_sm
    Ω27b = Ω27CG*Pb_pi
    Ω27r = Ω27CG*Pr_pi
    Ω37r = Ω37CG*Pr_sp
    Ω37b = Ω37CG*Pb_sp
    
    Ω28r = Ω28CG*Pr_sm
    Ω28b = Ω28CG*Pb_sm
    Ω38b = Ω38CG*Pb_pi
    Ω38r = Ω38CG*Pr_pi
    Ω48r = Ω48CG*Pr_sp
    Ω48b = Ω48CG*Pb_sp

    Ω39r = Ω39CG*Pr_sm
    Ω39b = Ω39CG*Pb_sm
    Ω49b = Ω49CG*Pb_pi
    Ω49r = Ω49CG*Pr_pi
    Ω59r = Ω59CG*Pr_sp
    Ω59b = Ω59CG*Pb_sp

    ϕ = self.ϕ        
    
    # ω0 = Zeeman splitting
    # ω = beam detuning
    def H00_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω06b**2 + Ω06b*Ω06r*np.exp(-1j*ω*t + 1j*ϕ)+ Ω06b*Ω06r*np.exp(+1j*ω*t - 1j*ϕ) + Ω06r**2)/(4*self.Δ)
    def H01_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω06b*Ω16b*np.exp(-1j*ω0*t) + Ω06r*Ω16b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω06b*Ω16r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω06r*Ω16r*np.exp(-1j*(ω0)*t))/(4*self.Δ)
    def H01d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω06b*Ω16b*np.exp(+1j*ω0*t) + Ω06r*Ω16b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω06b*Ω16r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω06r*Ω16r*np.exp(+1j*(ω0)*t) )/(4*self.Δ)
    def H02_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω06b*Ω26b*np.exp(-2j*ω0*t) + Ω06r*Ω26b*np.exp(+1j*(ω-2*ω0)*t -1j*ϕ) + Ω06b*Ω26r*np.exp(-1j*(ω+2*ω0)*t +1j*ϕ) + Ω06r*Ω26r*np.exp(-2j*ω0*t))/(4*self.Δ)
    def H02d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω06b*Ω26b*np.exp(+2j*ω0*t) + Ω06r*Ω26b*np.exp(-1j*(ω-2*ω0)*t +1j*ϕ) + Ω06b*Ω26r*np.exp(+1j*(ω+2*ω0)*t -1j*ϕ) + Ω06r*Ω26r*np.exp(+2j*ω0*t))/(4*self.Δ)
    
    def H11_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω16b**2 + Ω16r**2 + Ω17b**2 + Ω17b*Ω17r*np.exp(-1j*ω*t +1j*ϕ)+ Ω17b*Ω17r*np.exp(+1j*ω*t -1j*ϕ) + Ω17r**2 + Ω16b*Ω16r*np.exp(-1j*ω*t +1j*ϕ)+ Ω16b*Ω16r*np.exp(+1j*ω*t -1j*ϕ))/(4*self.Δ)
    def H12_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω16b*Ω26b*np.exp(-1j*ω0*t) + Ω16r*Ω26b*np.exp(+1j*(ω-ω0)*t-1j*ϕ)+ Ω16b*Ω26r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω16r*Ω26r*np.exp(-1j*(ω0)*t) + Ω27b*Ω17b*np.exp(-1j*ω0*t) + Ω17r*Ω27b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω17b*Ω27r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω17r*Ω27r*np.exp(-1j*(ω0)*t))/(4*self.Δ)
    def H12d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω16b*Ω26b*np.exp(+1j*ω0*t) + Ω16r*Ω26b*np.exp(-1j*(ω-ω0)*t+1j*ϕ)+ Ω16b*Ω26r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω16r*Ω26r*np.exp(+1j*(ω0)*t) + Ω27b*Ω17b*np.exp(+1j*ω0*t) + Ω17r*Ω27b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω17b*Ω27r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω17r*Ω27r*np.exp(+1j*(ω0)*t))/(4*self.Δ)
    def H13_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω17b*Ω37b*np.exp(-2j*ω0*t) +Ω17r*Ω37b*np.exp(+1j*(ω-2*ω0)*t+1j*ϕ) +Ω17b*Ω37r*np.exp(-1j*(ω+2*ω0)*t-1j*ϕ) +Ω17r*Ω37r*np.exp(-2j*ω0*t) )/(4*self.Δ)
    def H13d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω17b*Ω37b*np.exp(+2j*ω0*t) +Ω17r*Ω37b*np.exp(-1j*(ω-2*ω0)*t-1j*ϕ) +Ω17b*Ω37r*np.exp(+1j*(ω+2*ω0)*t+1j*ϕ) +Ω17r*Ω37r*np.exp(+2j*ω0*t) )/(4*self.Δ)
    
    def H22_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω26b**2 + Ω26b*Ω26r*np.exp(-1j*ω*t+1j*ϕ) + Ω26b*Ω26r*np.exp(1j*ω*t-1j*ϕ) +Ω26r**2 +Ω27b**2 + Ω27b*Ω27r*np.exp(-1j*ω*t+1j*ϕ) + Ω27b*Ω27r*np.exp(1j*ω*t-1j*ϕ) + Ω27r**2 +Ω28b**2 + Ω28b*Ω28r*np.exp(-1j*ω*t+1j*ϕ) + Ω28b*Ω28r*np.exp(1j*ω*t-1j*ϕ) +Ω28r**2)/(4*self.Δ)
    def H23_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω27b*Ω37b*np.exp(-1j*ω0*t) + Ω27r*Ω37b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω27b*Ω37r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω27r*Ω37r*np.exp(-1j*(ω0)*t) +Ω28b*Ω38b*np.exp(-1j*ω0*t) + Ω28r*Ω38b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω28b*Ω38r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω28r*Ω38r*np.exp(-1j*(ω0)*t))/(4*self.Δ)
    def H23d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω27b*Ω37b*np.exp(+1j*ω0*t) + Ω27r*Ω37b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω27b*Ω37r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω27r*Ω37r*np.exp(+1j*(ω0)*t) +Ω28b*Ω38b*np.exp(+1j*ω0*t) + Ω28r*Ω38b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω28b*Ω38r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω28r*Ω38r*np.exp(+1j*(ω0)*t))/(4*self.Δ)
    def H24_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω28b*Ω48b*np.exp(-2j*ω0*t) + Ω28r*Ω48b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) + Ω28b*Ω48r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)+ Ω28r*Ω48r*np.exp(-2j*ω0*t))/(4*self.Δ)
    def H24d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω28b*Ω48b*np.exp(+2j*ω0*t) + Ω28r*Ω48b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) + Ω28b*Ω48r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)+ Ω28r*Ω48r*np.exp(+2j*ω0*t))/(4*self.Δ)
    
    def H33_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω37b**2 +Ω37b*Ω37r*np.exp(-1j*ω*t+1j*ϕ) +Ω37b*Ω37r*np.exp(+1j*ω*t-1j*ϕ) +Ω37r**2 +Ω38b**2 +Ω38b*Ω38r*np.exp(+1j*ω*t-1j*ϕ) +Ω38b*Ω38r*np.exp(-1j*ω*t+1j*ϕ) +Ω38r**2 +Ω39b**2 +Ω39b*Ω39r*np.exp(-1j*ω*t+1j*ϕ) +Ω39b*Ω39r*np.exp(+1j*ω*t-1j*ϕ) +Ω39r**2)/(4*self.Δ)
    def H34_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω38b*Ω48b*np.exp(-1j*ω0*t) +Ω38r*Ω48b*np.exp(-1j*(ω0)*t-1j*ϕ) +Ω38b*Ω48r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω38r*Ω48r*np.exp(-1j*(ω+ω0)*t) +Ω39b*Ω49b*np.exp(-1j*ω0*t) +Ω39r*Ω49b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω39b*Ω49r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω39r*Ω49r*np.exp(-1j*(ω0)*t))/(4*self.Δ)
    def H34d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω38b*Ω48b*np.exp(+1j*ω0*t) +Ω38r*Ω48b*np.exp(+1j*(ω0)*t+1j*ϕ) +Ω38b*Ω48r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω38r*Ω48r*np.exp(+1j*(ω+ω0)*t) +Ω39b*Ω49b*np.exp(+1j*ω0*t) +Ω39r*Ω49b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω39b*Ω49r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω39r*Ω49r*np.exp(+1j*(ω0)*t))/(4*self.Δ)
    def H35_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω39b*Ω59b*np.exp(-2j*ω0*t) +Ω39r*Ω59b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω39b*Ω59r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)  +Ω39r*Ω59r*np.exp(-2j*ω0*t))/(4*self.Δ)
    def H35d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω39b*Ω59b*np.exp(+2j*ω0*t) +Ω39r*Ω59b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω39b*Ω59r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)  +Ω39r*Ω59r*np.exp(+2j*ω0*t))/(4*self.Δ)
    
    def H44_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω48b**2 +Ω48b*Ω48r*np.exp(-1j*ω*t+1j*ϕ) +Ω48b*Ω48r*np.exp(+1j*ω*t-1j*ϕ)+Ω48r**2 +Ω49b**2 +Ω49b*Ω49r*np.exp(+1j*ω*t-1j*ϕ) +Ω49b*Ω49r*np.exp(-1j*ω*t+1j*ϕ) + Ω49r**2)/(4*self.Δ)
    def H45_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω49b*Ω59b*np.exp(-1j*ω0*t) + Ω49r*Ω59b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω49r*Ω59r*np.exp(-1j*(ω0)*t) + Ω49b*Ω59r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(4*self.Δ)
    def H45d_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω49b*Ω59b*np.exp(+1j*ω0*t) + Ω49r*Ω59b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω49r*Ω59r*np.exp(+1j*(ω0)*t) + Ω49b*Ω59r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(4*self.Δ)
    
    def H55_t(t,args):
        ω = args['ω']
        ω0 = args['ω0']
        return -(Ω59b**2 + Ω59b*Ω59r*np.exp(-1j*ω*t+1j*ϕ) + Ω59b*Ω59r*np.exp(+1j*ω*t-1j*ϕ) +Ω59r**2)/(4*self.Δ)

    H00 = basis(6,0)*basis(6,0).dag()
    H01 = basis(6,1)*basis(6,0).dag()
    H02 = basis(6,2)*basis(6,0).dag()
    H03 = basis(6,3)*basis(6,0).dag()
    H04 = basis(6,4)*basis(6,0).dag()
    H05 = basis(6,5)*basis(6,0).dag()
    
    H11 = basis(6,1)*basis(6,1).dag()
    H12 = basis(6,2)*basis(6,1).dag()
    H13 = basis(6,3)*basis(6,1).dag()
    H14 = basis(6,4)*basis(6,1).dag()
    H15 = basis(6,5)*basis(6,1).dag()
    
    H22 = basis(6,2)*basis(6,2).dag()
    H23 = basis(6,3)*basis(6,2).dag()
    H24 = basis(6,4)*basis(6,2).dag()
    H25 = basis(6,5)*basis(6,2).dag()
    
    H33 = basis(6,3)*basis(6,3).dag()
    H34 = basis(6,4)*basis(6,3).dag()
    H35 = basis(6,5)*basis(6,3).dag()
    
    H44 = basis(6,4)*basis(6,4).dag()
    H45 = basis(6,5)*basis(6,4).dag()
    
    H55 = basis(6,5)*basis(6,5).dag()
    
    self.H = [[H00,H00_t],[H01,H01_t],[H01.dag(),H01d_t],[H02,H02_t],[H02.dag(),H02d_t],
              [H11,H11_t],[H12,H12_t],[H12.dag(),H12d_t],[H13,H13_t],[H13.dag(),H13d_t],
              [H22,H22_t],[H23,H23_t],[H23.dag(),H23d_t],[H24,H24_t],[H24.dag(),H24d_t],
              [H33,H33_t],[H34,H34_t],[H34.dag(),H34d_t],[H35,H35_t],[H35.dag(),H35d_t],
              [H44,H44_t],[H45,H45_t],[H45.dag(),H45d_t],
              [H55,H55_t]]