import numpy as np
from qutip import *
from PhotonScatteringFuncs import *
from scipy.signal import find_peaks
from tqdm.notebook import tqdm
import sympy as sp
from scipy.signal import find_peaks

class sim:
    def __init__(self,
                 transition = '+5/2<->-1/2',
                 Pr = 0.18,   # power in Rpi
                 w0r = 30e-6,   # Rpi waist
                 r_sp = 0,   # fraction of rpi power in sigma + 
                 r_pi = 0,   # fractopm pf rpi power in pi
                 Pb = 0.18,   # power in Rsig
                 w0b = 30e-6,   # Rsig waist
                 b_sp = 1/3,   # fraction of rsig power in sigma + 
                 b_pi = 1/3,   # fraction of rsig power in pi
                 ω = 2*np.pi*3.71e6,   # raman beam detuning
                 ω0 = 2*np.pi*2.6338*1e6,   # D5/2 zeeman splitting
                 Δ = -2*np.pi*44e12,   # P3/2 detuning
                 Δc = -2*np.pi*658e12,   # P3/2 detuning (counter rotating paths)
                 ΔF = -2*np.pi*1322e12,   # F7/2 detuning
                 carrier = False,   # True if driving +5/2<->+3/2 two-photon
                 ls_854 = 0,   # Lightshift on +1/2 from 854 beam (0 if carrier = False)
                 μF = 2.309,   # matrix element to the F state manifolds
                 PS_power = 2,   # sin ramp exponent in pulse shaping
                 counter_rot = False,   # True if include counter rotating terms in sim / analytics
                 ϕ = 0,   # phase difference between Raman beams
                 ls_order = 8,   # order to which a.c. stark shifts are calculated
                 rabi_order = 4):   # order to which analytic rabi freq is calculated
        
        self.transition = transition
        self.Pr = Pr
        self.w0r = w0r
        self.r_sp = r_sp
        self.r_pi = r_pi
        self.Pb = Pb
        self.w0b = w0b
        self.b_sp = b_sp
        self.b_pi = b_pi
        self.ω = ω
        self.ω0 = ω0
        self.ω01 = self.ω0
        self.ω12 = self.ω0
        self.ω23 = self.ω0
        self.ω34 = self.ω0
        self.ω45 = self.ω0
        self.Δ = Δ
        self.Δc = Δc
        self.ΔF = ΔF
        self.carrier = carrier
        self.ls_854 = ls_854
        self.μF = μF
        self.PS_power = PS_power
        self.counter_rot = counter_rot
        self.ϕ = ϕ
        self.ls_order = ls_order
        self.rabi_order = rabi_order
        
        # Experiment data, taken from Ca40_multiphoton / experiment data / data_analysis.ipynb
        
        self.RID_rpi = np.array([180.0, 152.0, 130.0, 112.0, 98.0, 86.0, 75.0, 67.0, 60.0, 54.5, 50.0, 45.0, 41.5, 38.0, 34.5, 32.0, 30.0, 27.8, 26.0, 24.3, 22.8, 21.4, 19.9, 18.8])
        self.tpi_2 = np.array([1.31e-06, 1.41e-06, 1.52e-06, 1.64e-06, 1.73e-06, 1.81e-06, 1.95e-06, 2.05e-06, 2.17e-06, 2.28e-06, 2.35e-06, 2.46e-06, 2.6e-06, 2.71e-06, 2.81e-06, 2.93e-06, 2.97e-06, 3.16e-06, 3.26e-06, 3.34e-06, 3.5e-06, 3.56e-06, 3.69e-06, 3.8e-06])
        self.δtpi_2 = np.array([1e-08, 1e-08, 1e-08, 1e-08, 1e-08, 1e-08, 1e-08, 1e-08, 2e-08, 1e-08, 2e-08, 2e-08, 2e-08, 3e-08, 2e-08, 3e-08, 3e-08, 2e-08, 3e-08, 4e-08, 4e-08, 4e-08, 5e-08, 5e-08])
        self.tpi_4 = np.array([2.329e-05, 2.729e-05, 3.21e-05, 3.72e-05, 4.199e-05, 4.863e-05, 5.5e-05, 6.106e-05, 6.764e-05, 7.375e-05, 8.147e-05, 8.712e-05, 9.771e-05, 0.00010537, 0.0001168, 0.00012667, 0.00013316, 0.00013962, 0.00015292, 0.00016413, 0.00017433, 0.00018492, 0.00019531, 0.00020794])
        self.δtpi_4 = np.array([1e-07, 1.3e-07, 2.2e-07, 1.6e-07, 2.4e-07, 2.6e-07, 2.3e-07, 3.9e-07, 4.6e-07, 5.5e-07, 5.5e-07, 1.01e-06, 6.3e-07, 8.7e-07, 7.4e-07, 7.1e-07, 8.9e-07, 8e-07, 9.2e-07, 2.41e-06, 1.51e-06, 3.75e-06, 5.9e-06, 3.95e-06])
        self.tpi_6 = np.array([0.00013909, 0.00017321, 0.00020856, 0.00026433, 0.00035042])
        self.δtpi_6 = np.array([1.4e-06, 2.14e-06, 9.77e-06, 1.218e-05, 2.767e-05])
        self.res_2 = np.array([2402465.0, 2403519.0, 2403638.0, 2402803.0, 2402483.0, 2403075.0, 2402438.0, 2403046.0, 2402666.0, 2402969.0, 2402522.0, 2403180.0, 2402591.0, 2402758.0, 2403014.0, 2403068.0, 2402934.0, 2402555.0, 2402928.0, 2402492.0, 2402747.0, 2402853.0, 2402693.0, 2402784.0])
        self.δres_2 = np.array([72.0, 59.0, 138.0, 80.0, 58.0, 103.0, 84.0, 63.0, 118.0, 91.0, 88.0, 110.0, 115.0, 111.0, 86.0, 100.0, 76.0, 84.0, 106.0, 105.0, 94.0, 107.0, 93.0, 70.0])
        self.res_4 = np.array([3693086.0, 3694211.0, 3695506.0, 3697549.0, 3698045.0, 3698729.0, 3699900.0, 3700067.0, 3700831.0, 3701458.0, 3701211.0, 3702202.0, 3701963.0, 3702430.0, 3703267.0, 3703982.0, 3703617.0, 3703494.0, 3703809.0, 3703724.0, 3704198.0, 3704598.0, 3704159.0, 3704378.0])
        self.δres_4 = np.array([302.0, 284.0, 385.0, 315.0, 274.0, 224.0, 99.0, 118.0, 104.0, 278.0, 156.0, 68.0, 48.0, 59.0, 50.0, 55.0, 70.0, 53.0, 66.0, 42.0, 38.0, 41.0, 24.0, 56.0])
        self.res_6 = np.array([3328099.0, 3329200.0, 3331130.0, 3331773.0, 3332437.0])
        self.δres_6 = np.array([47.0, 3.0, 40.0, 28.0, 28.0])
        self.p32_mean_4 = np.array([0.0448, 0.0357, 0.03, 0.031, 0.0238, 0.0176, 0.0195, 0.0224, 0.0162, 0.0124, 0.0119, 0.0119, 0.0124, 0.0105, 0.011, 0.009, 0.01, 0.0071, 0.0057, 0.0052, 0.0043, 0.0029, 0.0048, 0.0076])
        self.δp32_mean_4 = np.array([0.007, 0.0074, 0.0053, 0.0043, 0.0043, 0.0034, 0.0036, 0.0041, 0.0042, 0.0028, 0.0031, 0.002, 0.0023, 0.0026, 0.0028, 0.0025, 0.0022, 0.0025, 0.0017, 0.0016, 0.0011, 0.0012, 0.002, 0.0021])
        self.p12_mean_4 = np.array([0.0181, 0.0152, 0.0129, 0.0186, 0.011, 0.0138, 0.0076, 0.0105, 0.0043, 0.0071, 0.0057, 0.0057, 0.0048, 0.0048, 0.0038, 0.0067, 0.0043, 0.0067, 0.0048, 0.0029, 0.0038, 0.0033, 0.0057, 0.0029])
        self.δp12_mean_4 = np.array([0.0037, 0.0033, 0.0029, 0.0039, 0.0027, 0.003, 0.0019, 0.0018, 0.0014, 0.0018, 0.0014, 0.0019, 0.0013, 0.0013, 0.0014, 0.0019, 0.0013, 0.0016, 0.0016, 0.0012, 0.0018, 0.001, 0.0019, 0.0012])
        self.m32_mean_4 = np.array([0.001, 0.001, 0.0024, 0.0014, 0.001, 0.0005, 0.0014, 0.0014, 0.001, 0.001, 0.0014, 0.0014, 0.0019, 0.0014, 0.0019, 0.0005, 0.0, 0.0005, 0.0014, 0.001, 0.0019, 0.001, 0.001, 0.0])
        self.δm32_mean_4 = np.array([0.0006, 0.0006, 0.0009, 0.0008, 0.0006, 0.0005, 0.001, 0.0008, 0.0006, 0.0006, 0.0008, 0.0008, 0.0009, 0.0008, 0.0013, 0.0005, 0.0, 0.0005, 0.0008, 0.0006, 0.0009, 0.0006, 0.0009, 0.0])
        self.m52_mean_4 = np.array([0.0038, 0.0029, 0.0062, 0.0019, 0.0019, 0.001, 0.0029, 0.0014, 0.0024, 0.0033, 0.0019, 0.0014, 0.0019, 0.001, 0.0019, 0.0014, 0.0033, 0.0019, 0.001, 0.0033, 0.0014, 0.0014, 0.0024, 0.0014])
        self.δm52_mean_4 = np.array([0.0013, 0.0012, 0.0018, 0.0009, 0.0009, 0.0006, 0.0012, 0.0008, 0.0013, 0.0014, 0.0009, 0.0008, 0.0011, 0.0006, 0.0009, 0.001, 0.0012, 0.0009, 0.0006, 0.001, 0.0008, 0.0008, 0.0011, 0.0008])
        self.p32_max_4 = np.array([0.11, 0.14, 0.08, 0.07, 0.06, 0.05, 0.06, 0.09, 0.07, 0.05, 0.06, 0.03, 0.03, 0.05, 0.05, 0.04, 0.03, 0.05, 0.03, 0.02, 0.01, 0.02, 0.04, 0.04])
        self.δp32_max_4 = np.array([0.0313, 0.0347, 0.0271, 0.0255, 0.0237, 0.0218, 0.0237, 0.0286, 0.0255, 0.0218, 0.0237, 0.0171, 0.0171, 0.0218, 0.0218, 0.0196, 0.0171, 0.0218, 0.0171, 0.014, 0.0099, 0.014, 0.0196, 0.0196])
        self.p12_max_4 = np.array([0.05, 0.06, 0.05, 0.06, 0.04, 0.04, 0.03, 0.03, 0.02, 0.03, 0.02, 0.03, 0.02, 0.0202, 0.02, 0.03, 0.02, 0.0202, 0.02, 0.02, 0.03, 0.01, 0.03, 0.02])
        self.δp12_max_4 = np.array([0.0218, 0.0237, 0.0218, 0.0237, 0.0196, 0.0196, 0.0171, 0.0171, 0.014, 0.0171, 0.014, 0.0171, 0.014, 0.0141, 0.014, 0.0171, 0.014, 0.0141, 0.014, 0.014, 0.0171, 0.0099, 0.0171, 0.014])
        self.m32_max_4 = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.0101, 0.02, 0.0101, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0101, 0.02, 0.01, 0.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.0])
        self.δm32_max_4 = np.array([0.0099, 0.0099, 0.0099, 0.0099, 0.0099, 0.01, 0.014, 0.01, 0.0099, 0.0099, 0.0099, 0.0099, 0.0099, 0.01, 0.014, 0.0099, 0.0, 0.0099, 0.0099, 0.0099, 0.0099, 0.0099, 0.014, 0.0])
        self.m52_max_4 = np.array([0.02, 0.02, 0.03, 0.01, 0.01, 0.01, 0.02, 0.01, 0.02, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01, 0.02, 0.02, 0.0101, 0.01, 0.01, 0.01, 0.01, 0.02, 0.01])
        self.δm52_max_4 = np.array([0.014, 0.014, 0.0171, 0.0099, 0.0099, 0.0099, 0.014, 0.0099, 0.014, 0.014, 0.0099, 0.0099, 0.014, 0.0099, 0.0099, 0.014, 0.014, 0.01, 0.0099, 0.0099, 0.0099, 0.0099, 0.014, 0.0099])
        self.p32_mean_6 = np.array([0.041, 0.0467, 0.0252, 0.0362, 0.0324])
        self.δp32_mean_6 = np.array([0.0073, 0.0085, 0.0048, 0.0061, 0.0046])
        self.p12_mean_6 = np.array([0.011, 0.0133, 0.0086, 0.0086, 0.0067])
        self.δp12_mean_6 = np.array([0.0018, 0.0022, 0.0021, 0.0014, 0.0018])
        self.m12_mean_6 = np.array([0.0295, 0.0219, 0.0152, 0.0119, 0.0124])
        self.δm12_mean_6 = np.array([0.0047, 0.0035, 0.0032, 0.0021, 0.0027])
        self.m52_mean_6 = np.array([0.0005, 0.0014, 0.0014, 0.0014, 0.001])
        self.δm52_mean_6 = np.array([0.0005, 0.0008, 0.0008, 0.0008, 0.0006])
        self.fid_4 = np.array([0.941, 0.9075, 0.9305, 0.9315, 0.9375, 0.9596, 0.9459, 0.9571, 0.9529, 0.9242, 0.939, 0.9008, 0.9163, 0.8852, 0.9022, 0.8819, 0.8847, 0.9005, 0.8864, 0.8739, 0.8355, 0.8029, 0.8333, 0.7962])
        self.δfid_4 = np.array([0.0124, 0.0148, 0.0127, 0.0136, 0.0094, 0.0081, 0.0141, 0.0107, 0.0093, 0.0103, 0.0154, 0.0122, 0.0128, 0.0216, 0.018, 0.0119, 0.0135, 0.0117, 0.0165, 0.0145, 0.0262, 0.0287, 0.0115, 0.0239])
        self.d52_splittings = np.array([2.51487242, 2.40204469, 2.54989117, 2.4705837 , 2.5844747 ,2.53840501, 2.61883663, 2.60509844, 2.65297022, 2.67113929])
        self.δd52_splittings = np.array([3.81506537e-05, 6.68857779e-05, 3.55727141e-05, 7.62923892e-05, 6.38425333e-05, 5.22479098e-05, 5.82881747e-05, 7.64665084e-05, 5.10474521e-05, 5.32115225e-05])
        self.rpi_splittings = np.array([100, 195, 100, 195, 100, 195, 100, 195, 100, 195])

        return

    
    
    def get_rabi_frequencies(self):
        # calculate single beam Rabi frequency from power, waists, and polarization vectors
        self.r_sm = 1 - self.r_sp - self.r_pi   # calculat ratio of power in sigma- 
        self.b_sm = 1 - self.b_sp - self.b_pi
        
        def get_intensity(P, w):
            e = 1.6e-19   # fundamental unit charge
            ħ = 1.055e-34   # reduced plank constant
            c = 3e8   # speed of light
            a0 = 5.292e-11   # bohr radius
            ϵ0 = 8.85e-12   # permitivity of free space
            μ = 3.283   # bohr magneton
            
            # constant to be multiplied by Clebsch-Gordan coefficient to get single beam rabi frequency
            ci = 2*(P**.5)*e*a0*μ/(w*ħ*((ϵ0*c*np.pi)**.5))
            return ci
        
        cr_sm = get_intensity(self.Pr*self.r_sm, self.w0r)
        cr_pi = get_intensity(self.Pr*self.r_pi, self.w0r)
        cr_sp = get_intensity(self.Pr*self.r_sp, self.w0r)
        
        cb_sm = get_intensity(self.Pb*self.b_sm, self.w0b)
        cb_pi = get_intensity(self.Pb*self.b_pi, self.w0b)
        cb_sp = get_intensity(self.Pb*self.b_sp, self.w0b)
               
        # functions imported from PhotonScatteringFuncs.py to calculate CGs
        mu_D52 = mu(3/2,5/2,1,2)
        Ca40_mat_dict_D52 = construct_mat_dict_fine_structure(3/2,5/2,1,2,mu_D52);
        
        # calculating CG coefficients between D and P m states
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
        
        # single beam rabi frequencies
        
        # red beam (rsig)
        self.Ω06r = cr_sm*Ω06CG
        self.Ω16r = cr_pi*Ω16CG
        self.Ω26r = cr_sp*Ω26CG
        self.Ω17r = cr_sm*Ω17CG
        self.Ω27r = cr_pi*Ω27CG
        self.Ω37r = cr_sp*Ω37CG 
        self.Ω28r = cr_sm*Ω28CG
        self.Ω38r = cr_pi*Ω38CG
        self.Ω48r = cr_sp*Ω48CG
        self.Ω39r = cr_sm*Ω39CG
        self.Ω49r = cr_pi*Ω49CG
        self.Ω59r = cr_sp*Ω59CG 
        
        # blue beam (pi)
        self.Ω06b = cb_sm*Ω06CG
        self.Ω16b = cb_pi*Ω16CG
        self.Ω26b = cb_sp*Ω26CG
        self.Ω17b = cb_sm*Ω17CG
        self.Ω27b = cb_pi*Ω27CG
        self.Ω37b = cb_sp*Ω37CG 
        self.Ω28b = cb_sm*Ω28CG
        self.Ω38b = cb_pi*Ω38CG
        self.Ω48b = cb_sp*Ω48CG
        self.Ω39b = cb_sm*Ω39CG
        self.Ω49b = cb_pi*Ω49CG
        self.Ω59b = cb_sp*Ω59CG
        
        # counter rotating single beam rabi frequencies
        # polarizations are flipped as emission -> absorption and vice-versa
        self.Ω06rc = cr_sp*Ω06CG
        self.Ω16rc = cr_pi*Ω16CG
        self.Ω26rc = cr_sm*Ω26CG
        self.Ω17rc = cr_sp*Ω17CG
        self.Ω27rc = cr_pi*Ω27CG
        self.Ω37rc = cr_sm*Ω37CG 
        self.Ω28rc = cr_sp*Ω28CG
        self.Ω38rc = cr_pi*Ω38CG
        self.Ω48rc = cr_sm*Ω48CG
        self.Ω39rc = cr_sp*Ω39CG
        self.Ω49rc = cr_pi*Ω49CG
        self.Ω59rc = cr_sm*Ω59CG 
        
        self.Ω06bc = cb_sp*Ω06CG
        self.Ω16bc = cb_pi*Ω16CG
        self.Ω26bc = cb_sm*Ω26CG
        self.Ω17bc = cb_sp*Ω17CG
        self.Ω27bc = cb_pi*Ω27CG
        self.Ω37bc = cb_sm*Ω37CG 
        self.Ω28bc = cb_sp*Ω28CG
        self.Ω38bc = cb_pi*Ω38CG
        self.Ω48bc = cb_sm*Ω48CG
        self.Ω39bc = cb_sp*Ω39CG
        self.Ω49bc = cb_pi*Ω49CG
        self.Ω59bc = cb_sm*Ω59CG
        
        # 3d5/2 <-> F7/2 Clebsch Gordan coefficients
        mu_F = mu(7/2,5/2,3,2)
        Ca40_mat_dict_F = construct_mat_dict_fine_structure(7/2,5/2,3,2,mu_F)
        
        Ω010CG = Ca40_mat_dict_F['5/2->7/2']
        Ω011CG = Ca40_mat_dict_F['5/2->5/2']
        Ω012CG = Ca40_mat_dict_F['5/2->3/2']
        Ω111CG = Ca40_mat_dict_F['3/2->5/2']
        Ω112CG = Ca40_mat_dict_F['3/2->3/2']
        Ω113CG = Ca40_mat_dict_F['3/2->1/2']
        Ω212CG = Ca40_mat_dict_F['1/2->3/2']
        Ω213CG = Ca40_mat_dict_F['1/2->1/2']
        Ω214CG = Ca40_mat_dict_F['1/2->-1/2']
        Ω313CG = Ca40_mat_dict_F['-1/2->1/2']
        Ω314CG = Ca40_mat_dict_F['-1/2->-1/2']
        Ω315CG = Ca40_mat_dict_F['-1/2->-3/2']
        Ω414CG = Ca40_mat_dict_F['-3/2->-1/2']
        Ω415CG = Ca40_mat_dict_F['-3/2->-3/2']
        Ω416CG = Ca40_mat_dict_F['-3/2->-5/2']
        Ω515CG = Ca40_mat_dict_F['-5/2->-3/2']
        Ω516CG = Ca40_mat_dict_F['-5/2->-5/2']
        Ω517CG = Ca40_mat_dict_F['-5/2->-7/2']
        
        μF = self.μF   # matrix element
        
        # Rsig beam F state single beam rabi frequencies
        self.Ω010r = cr_sp*Ω010CG*μF/3.283   # divided by P3/2 matrix element
        self.Ω011r = cr_pi*Ω011CG*μF/3.283
        self.Ω012r = cr_sm*Ω012CG*μF/3.283
        self.Ω111r = cr_sp*Ω111CG*μF/3.283
        self.Ω112r = cr_pi*Ω112CG*μF/3.283
        self.Ω113r = cr_sm*Ω113CG*μF/3.283
        self.Ω212r = cr_sp*Ω212CG*μF/3.283
        self.Ω213r = cr_pi*Ω213CG*μF/3.283
        self.Ω214r = cr_sm*Ω214CG*μF/3.283
        self.Ω313r = cr_sp*Ω313CG*μF/3.283
        self.Ω314r = cr_pi*Ω314CG*μF/3.283
        self.Ω315r = cr_sm*Ω315CG*μF/3.283
        self.Ω414r = cr_sp*Ω414CG*μF/3.283
        self.Ω415r = cr_pi*Ω415CG*μF/3.283
        self.Ω416r = cr_sm*Ω416CG*μF/3.283
        self.Ω515r = cr_sp*Ω515CG*μF/3.283
        self.Ω516r = cr_pi*Ω516CG*μF/3.283
        self.Ω517r = cr_sm*Ω517CG*μF/3.283
        
        # Rpi beam F state single beam rabi frequencies
        self.Ω010b = cb_sp*Ω010CG*μF/3.283
        self.Ω011b = cb_pi*Ω011CG*μF/3.283
        self.Ω012b = cb_sm*Ω012CG*μF/3.283
        self.Ω111b = cb_sp*Ω111CG*μF/3.283
        self.Ω112b = cb_pi*Ω112CG*μF/3.283
        self.Ω113b = cb_sm*Ω113CG*μF/3.283
        self.Ω212b = cb_sp*Ω212CG*μF/3.283
        self.Ω213b = cb_pi*Ω213CG*μF/3.283
        self.Ω214b = cb_sm*Ω214CG*μF/3.283
        self.Ω313b = cb_sp*Ω313CG*μF/3.283
        self.Ω314b = cb_pi*Ω314CG*μF/3.283
        self.Ω315b = cb_sm*Ω315CG*μF/3.283
        self.Ω414b = cb_sp*Ω414CG*μF/3.283
        self.Ω415b = cb_pi*Ω415CG*μF/3.283
        self.Ω416b = cb_sm*Ω416CG*μF/3.283
        self.Ω515b = cb_sp*Ω515CG*μF/3.283
        self.Ω516b = cb_pi*Ω516CG*μF/3.283
        self.Ω517b = cb_sm*Ω517CG*μF/3.283  
        
        # create sympy variables of single beam rabi frequencies
        Ω06r, Ω16r, Ω17r, Ω26r, Ω27r, Ω28r, Ω37r, Ω38r, Ω39r, Ω48r, Ω49r, Ω59r = sp.symbols('Ω06r Ω16r Ω17r Ω26r Ω27r Ω28r Ω37r Ω38r Ω39r Ω48r Ω49r Ω59r')
        Ω06rc, Ω16rc, Ω17rc, Ω26rc, Ω27rc, Ω28rc, Ω37rc, Ω38rc, Ω39rc, Ω48rc, Ω49rc, Ω59rc = sp.symbols('Ω06rc Ω16rc Ω17rc Ω26rc Ω27rc Ω28rc Ω37rc Ω38rc Ω39rc Ω48rc Ω49rc Ω59rc')
        Ω012r, Ω112r, Ω212r, Ω113r, Ω213r, Ω313r, Ω214r, Ω314r, Ω414r, Ω315r, Ω415r, Ω515r = sp.symbols('Ω012r Ω112r Ω212r Ω113r Ω213r Ω313r Ω214r Ω314r Ω414r Ω315r Ω415r Ω515r')
        Ω06b, Ω16b, Ω17b, Ω26b, Ω27b, Ω28b, Ω37b, Ω38b, Ω39b, Ω48b, Ω49b, Ω59b = sp.symbols('Ω06b Ω16b Ω17b Ω26b Ω27b Ω28b Ω37b Ω38b Ω39b Ω48b Ω49b Ω59b')
        Ω06bc, Ω16bc, Ω17bc, Ω26bc, Ω27bc, Ω28bc, Ω37bc, Ω38bc, Ω39bc, Ω48bc, Ω49bc, Ω59bc = sp.symbols('Ω06bc Ω16bc Ω17bc Ω26bc Ω27bc Ω28bc Ω37bc Ω38bc Ω39bc Ω48bc Ω49bc Ω59bc')
        Ω012b, Ω112b, Ω212b, Ω113b, Ω213b, Ω313b, Ω214b, Ω314b, Ω414b, Ω315b, Ω415b, Ω515b = sp.symbols('Ω012b Ω112b Ω212b Ω113b Ω213b Ω313b Ω214b Ω314b Ω414b Ω315b Ω415b Ω515b')
        Δ = sp.symbols('Δ')
        Δf = sp.symbols('Δf')
        Δc = sp.symbols('Δc')
        ωr = sp.symbols('ωr')
        ω0 = sp.symbols('ω0')
        ω01, ω12, ω23, ω34, ω45 = sp.symbols('ω01 ω12 ω23 ω34 ω45')

        # list of single beam rabi frequencies as sympy variables
        self.symbols = (Ω06r, Ω16r, Ω26r, Ω17r, Ω27r, Ω37r, Ω28r, Ω38r, Ω48r, Ω39r, Ω49r, Ω59r, 
                        Ω06b, Ω16b, Ω26b, Ω17b, Ω27b, Ω37b, Ω28b, Ω38b, Ω48b, Ω39b, Ω49b, Ω59b, 
                        Ω06rc, Ω16rc, Ω26rc, Ω17rc, Ω27rc, Ω37rc, Ω28rc, Ω38rc, Ω48rc, Ω39rc, Ω49rc, Ω59rc, 
                        Ω06bc, Ω16bc, Ω26bc, Ω17bc, Ω27bc, Ω37bc, Ω28bc, Ω38bc, Ω48bc, Ω39bc, Ω49bc, Ω59bc, 
                        Ω012r, Ω112r, Ω212r, Ω113r, Ω213r, Ω313r, Ω214r, Ω314r, Ω414r, Ω315r, Ω415r, Ω515r, 
                        Ω012b, Ω112b, Ω212b, Ω113b, Ω213b, Ω313b, Ω214b, Ω314b, Ω414b, Ω315b, Ω415b, Ω515b, 
                        Δ, Δc, Δf,ωr, ω0, ω01, ω12, ω23, ω34, ω45)
        
        # list of the values of each single beam Rabi frequencies
        # will later map the values in nums to the sympy variables in symbols to convert analytic expressions to actual numbers
        self.nums= (self.Ω06r, self.Ω16r, self.Ω26r, self.Ω17r, self.Ω27r, self.Ω37r, self.Ω28r, self.Ω38r,  self.Ω48r, self.Ω39r, self.Ω49r, self.Ω59r, 
                    self.Ω06b, self.Ω16b, self.Ω26b, self.Ω17b, self.Ω27b, self.Ω37b, self.Ω28b, self.Ω38b, self.Ω48b, self.Ω39b, self.Ω49b, self.Ω59b, 
                    self.Ω06rc, self.Ω16rc, self.Ω26rc, self.Ω17rc, self.Ω27rc, self.Ω37rc, self.Ω28rc, self.Ω38rc,  self.Ω48rc, self.Ω39rc, self.Ω49rc, self.Ω59rc, 
                    self.Ω06bc, self.Ω16bc, self.Ω26bc, self.Ω17bc, self.Ω27bc, self.Ω37bc, self.Ω28bc, self.Ω38bc, self.Ω48bc, self.Ω39bc, self.Ω49bc, self.Ω59bc, 
                    self.Ω012r, self.Ω112r, self.Ω212r, self.Ω113r, self.Ω213r, self.Ω313r, self.Ω214r, self.Ω314r,  self.Ω414r, self.Ω315r, self.Ω415r, self.Ω515r, 
                    self.Ω012b, self.Ω112b, self.Ω212b, self.Ω113b, self.Ω213b, self.Ω313b, self.Ω214b, self.Ω314b,  self.Ω414b, self.Ω315b, self.Ω415b, self.Ω515b,
                    self.Δ, self.Δc, self.ΔF, self.ω, self.ω0, self.ω01, self.ω12, self.ω23, self.ω34, self.ω45)          
        
        return