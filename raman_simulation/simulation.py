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
    
    def simulate(self, t):
        # simulation of 6 level system in D5/2
        # P states have been adiabatically eliminated, each coupling between D states is a two-photon coupling
        
        self.ψ = basis(6,0)   # intialize state vector
        
        self.get_rabi_frequencies()   # refresh values of single beam rabi frequencies, incase power has been updated
        
        # basic terms
        Ω06r = self.Ω06r
        Ω16r = self.Ω16r
        Ω26r = self.Ω26r
        Ω17r = self.Ω17r
        Ω27r = self.Ω27r
        Ω37r = self.Ω37r
        Ω28r = self.Ω28r
        Ω38r = self.Ω38r
        Ω48r = self.Ω48r 
        Ω39r = self.Ω39r
        Ω49r = self.Ω49r
        Ω59r = self.Ω59r 
        Ω06b = self.Ω06b
        Ω16b = self.Ω16b
        Ω26b = self.Ω26b
        Ω17b = self.Ω17b
        Ω27b = self.Ω27b
        Ω37b = self.Ω37b
        Ω28b = self.Ω28b
        Ω38b = self.Ω38b
        Ω48b = self.Ω48b 
        Ω39b = self.Ω39b
        Ω49b = self.Ω49b
        Ω59b = self.Ω59b 
        
        # counter rotating terms
        Ω06rc = self.Ω06rc
        Ω16rc = self.Ω16rc
        Ω26rc = self.Ω26rc
        Ω17rc = self.Ω17rc
        Ω27rc = self.Ω27rc
        Ω37rc = self.Ω37rc
        Ω28rc = self.Ω28rc
        Ω38rc = self.Ω38rc
        Ω48rc = self.Ω48rc 
        Ω39rc = self.Ω39rc
        Ω49rc = self.Ω49rc
        Ω59rc = self.Ω59rc 
        Ω06bc = self.Ω06bc
        Ω16bc = self.Ω16bc
        Ω26bc = self.Ω26bc
        Ω17bc = self.Ω17bc
        Ω27bc = self.Ω27bc
        Ω37bc = self.Ω37bc
        Ω28bc = self.Ω28bc
        Ω38bc = self.Ω38bc
        Ω48bc = self.Ω48bc 
        Ω39bc = self.Ω39bc
        Ω49bc = self.Ω49bc
        Ω59bc = self.Ω59bc 
        
        # F states
        Ω010r = self.Ω010r
        Ω011r = self.Ω011r
        Ω012r = self.Ω012r
        Ω111r = self.Ω111r 
        Ω112r = self.Ω112r 
        Ω113r = self.Ω113r
        Ω212r = self.Ω212r 
        Ω213r = self.Ω213r
        Ω214r = self.Ω214r 
        Ω313r = self.Ω313r
        Ω314r = self.Ω314r
        Ω315r = self.Ω315r
        Ω414r = self.Ω414r
        Ω415r = self.Ω415r
        Ω416r = self.Ω416r 
        Ω515r = self.Ω515r 
        Ω516r = self.Ω516r
        Ω517r = self.Ω517r
        
        Ω010b = self.Ω010b
        Ω011b = self.Ω011b
        Ω012b = self.Ω012b
        Ω111b = self.Ω111b 
        Ω112b = self.Ω112b 
        Ω113b = self.Ω113b
        Ω212b = self.Ω212b 
        Ω213b = self.Ω213b
        Ω214b = self.Ω214b 
        Ω313b = self.Ω313b
        Ω314b = self.Ω314b
        Ω315b = self.Ω315b
        Ω414b = self.Ω414b
        Ω415b = self.Ω415b
        Ω416b = self.Ω416b 
        Ω515b = self.Ω515b 
        Ω516b = self.Ω516b
        Ω517b = self.Ω517b

        ϕ = self.ϕ   # raman beam relative phase
        
        # basic terms
        def H00_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06b**2 + Ω06b*Ω06r*np.exp(-1j*ω*t + 1j*ϕ)+ Ω06b*Ω06r*np.exp(+1j*ω*t - 1j*ϕ) + Ω06r**2)/(-4*self.Δ)
        def H01_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06b*Ω16b*np.exp(-1j*ω0*t) + Ω06r*Ω16b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω06b*Ω16r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω06r*Ω16r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
        def H01d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06b*Ω16b*np.exp(+1j*ω0*t) + Ω06r*Ω16b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω06b*Ω16r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω06r*Ω16r*np.exp(+1j*(ω0)*t) )/(-4*self.Δ)
        def H02_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06b*Ω26b*np.exp(-2j*ω0*t) + Ω06r*Ω26b*np.exp(+1j*(ω-2*ω0)*t -1j*ϕ) + Ω06b*Ω26r*np.exp(-1j*(ω+2*ω0)*t +1j*ϕ) + Ω06r*Ω26r*np.exp(-2j*ω0*t))/(-4*self.Δ)
        def H02d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06b*Ω26b*np.exp(+2j*ω0*t) + Ω06r*Ω26b*np.exp(-1j*(ω-2*ω0)*t +1j*ϕ) + Ω06b*Ω26r*np.exp(+1j*(ω+2*ω0)*t -1j*ϕ) + Ω06r*Ω26r*np.exp(+2j*ω0*t))/(-4*self.Δ)
    
        def H11_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16b**2 + Ω16r**2 + Ω17b**2 + Ω17b*Ω17r*np.exp(-1j*ω*t +1j*ϕ)+ Ω17b*Ω17r*np.exp(+1j*ω*t -1j*ϕ) + Ω17r**2 + Ω16b*Ω16r*np.exp(-1j*ω*t +1j*ϕ)+ Ω16b*Ω16r*np.exp(+1j*ω*t -1j*ϕ))/(-4*self.Δ) 
        def H12_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16b*Ω26b*np.exp(-1j*ω0*t) + Ω16r*Ω26b*np.exp(+1j*(ω-ω0)*t-1j*ϕ)+ Ω16b*Ω26r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω16r*Ω26r*np.exp(-1j*(ω0)*t) + Ω27b*Ω17b*np.exp(-1j*ω0*t) + Ω17r*Ω27b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω17b*Ω27r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω17r*Ω27r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
        def H12d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16b*Ω26b*np.exp(+1j*ω0*t) + Ω16r*Ω26b*np.exp(-1j*(ω-ω0)*t+1j*ϕ)+ Ω16b*Ω26r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω16r*Ω26r*np.exp(+1j*(ω0)*t) + Ω27b*Ω17b*np.exp(+1j*ω0*t) + Ω17r*Ω27b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω17b*Ω27r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω17r*Ω27r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
        def H13_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω17b*Ω37b*np.exp(-2j*ω0*t) +Ω17r*Ω37b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω17b*Ω37r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ) +Ω17r*Ω37r*np.exp(-2j*ω0*t))/(-4*self.Δ)
        def H13d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω17b*Ω37b*np.exp(+2j*ω0*t) +Ω17r*Ω37b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω17b*Ω37r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ) +Ω17r*Ω37r*np.exp(+2j*ω0*t) )/(-4*self.Δ)
        
        def H22_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω26b**2 + Ω26b*Ω26r*np.exp(-1j*ω*t+1j*ϕ) + Ω26b*Ω26r*np.exp(1j*ω*t-1j*ϕ) +Ω26r**2 +Ω27b**2 + Ω27b*Ω27r*np.exp(-1j*ω*t+1j*ϕ) + Ω27b*Ω27r*np.exp(1j*ω*t-1j*ϕ) + Ω27r**2 +Ω28b**2 + Ω28b*Ω28r*np.exp(-1j*ω*t+1j*ϕ) + Ω28b*Ω28r*np.exp(1j*ω*t-1j*ϕ) +Ω28r**2)/(-4*self.Δ)  - self.ls_854
        def H23_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω27b*Ω37b*np.exp(-1j*ω0*t) + Ω27r*Ω37b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω27b*Ω37r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω27r*Ω37r*np.exp(-1j*(ω0)*t) +Ω28b*Ω38b*np.exp(-1j*ω0*t) + Ω28r*Ω38b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω28b*Ω38r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω28r*Ω38r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
        def H23d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω27b*Ω37b*np.exp(+1j*ω0*t) + Ω27r*Ω37b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω27b*Ω37r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω27r*Ω37r*np.exp(+1j*(ω0)*t) +Ω28b*Ω38b*np.exp(+1j*ω0*t) + Ω28r*Ω38b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω28b*Ω38r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω28r*Ω38r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
        def H24_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω28b*Ω48b*np.exp(-2j*ω0*t) + Ω28r*Ω48b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) + Ω28b*Ω48r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)+ Ω28r*Ω48r*np.exp(-2j*ω0*t))/(-4*self.Δ)
        def H24d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω28b*Ω48b*np.exp(+2j*ω0*t) + Ω28r*Ω48b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) + Ω28b*Ω48r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)+ Ω28r*Ω48r*np.exp(+2j*ω0*t))/(-4*self.Δ)
        
        def H33_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω37b**2 +Ω37b*Ω37r*np.exp(-1j*ω*t+1j*ϕ) +Ω37b*Ω37r*np.exp(+1j*ω*t-1j*ϕ) +Ω37r**2 +Ω38b**2 +Ω38b*Ω38r*np.exp(+1j*ω*t-1j*ϕ) +Ω38b*Ω38r*np.exp(-1j*ω*t+1j*ϕ) +Ω38r**2 +Ω39b**2 +Ω39b*Ω39r*np.exp(-1j*ω*t+1j*ϕ) +Ω39b*Ω39r*np.exp(+1j*ω*t-1j*ϕ) +Ω39r**2)/(-4*self.Δ) - 3*self.ls_854
        def H34_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω38b*Ω48b*np.exp(-1j*ω0*t) +Ω38r*Ω48b*np.exp(1j*(ω-ω0)*t-1j*ϕ) +Ω38b*Ω48r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω38r*Ω48r*np.exp(-1j*(ω0)*t) +Ω39b*Ω49b*np.exp(-1j*ω0*t) +Ω39r*Ω49b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω39b*Ω49r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω39r*Ω49r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
        def H34d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω38b*Ω48b*np.exp(+1j*ω0*t) +Ω38r*Ω48b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω38b*Ω48r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω38r*Ω48r*np.exp(+1j*(ω0)*t) +Ω39b*Ω49b*np.exp(+1j*ω0*t) +Ω39r*Ω49b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω39b*Ω49r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω39r*Ω49r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
        def H35_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω39b*Ω59b*np.exp(-2j*ω0*t) +Ω39r*Ω59b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω39b*Ω59r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)  +Ω39r*Ω59r*np.exp(-2j*ω0*t))/(-4*self.Δ)
        def H35d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω39b*Ω59b*np.exp(+2j*ω0*t) +Ω39r*Ω59b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω39b*Ω59r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)  +Ω39r*Ω59r*np.exp(+2j*ω0*t))/(-4*self.Δ)
        
        def H44_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω48b**2 +Ω48b*Ω48r*np.exp(-1j*ω*t+1j*ϕ) +Ω48b*Ω48r*np.exp(+1j*ω*t-1j*ϕ)+Ω48r**2 +Ω49b**2 +Ω49b*Ω49r*np.exp(+1j*ω*t-1j*ϕ) +Ω49b*Ω49r*np.exp(-1j*ω*t+1j*ϕ) + Ω49r**2)/(-4*self.Δ) - 6*self.ls_854 
        def H45_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω49b*Ω59b*np.exp(-1j*ω0*t) + Ω49r*Ω59b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω49r*Ω59r*np.exp(-1j*(ω0)*t) + Ω49b*Ω59r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.Δ)
        def H45d_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω49b*Ω59b*np.exp(+1j*ω0*t) + Ω49r*Ω59b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω49r*Ω59r*np.exp(+1j*(ω0)*t) + Ω49b*Ω59r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.Δ)
        def H55_t(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω59b**2 + Ω59b*Ω59r*np.exp(-1j*ω*t+1j*ϕ) + Ω59b*Ω59r*np.exp(+1j*ω*t-1j*ϕ) +Ω59r**2)/(-4*self.Δ) - 10*self.ls_854
        
        
        
        # F states
        
        def H00_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω012b**2 + Ω012b*Ω012r*np.exp(-1j*ω*t + 1j*ϕ)+ Ω012b*Ω012r*np.exp(+1j*ω*t - 1j*ϕ) + Ω012r**2)/(-4*self.ΔF)\
                   -(Ω010b**2 + Ω010r**2 + Ω010r*Ω010b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)) + Ω011b**2 + Ω011r**2 + Ω011r*Ω011b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)))/(-4*self.ΔF)
        def H01_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω012b*Ω112b*np.exp(-1j*ω0*t) + Ω012r*Ω112b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω012b*Ω112r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω012r*Ω112r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)\
                   -(Ω011b*Ω111b*np.exp(-1j*ω0*t) + Ω011r*Ω111b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω011b*Ω111r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω011r*Ω111r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
        def H01d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω012b*Ω112b*np.exp(+1j*ω0*t) + Ω012r*Ω112b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω012b*Ω112r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω012r*Ω112r*np.exp(+1j*(ω0)*t) )/(-4*self.ΔF)\
                   -(Ω011b*Ω111b*np.exp(+1j*ω0*t) + Ω011r*Ω111b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω011b*Ω111r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω011r*Ω111r*np.exp(+1j*(ω0)*t) )/(-4*self.ΔF)
        def H02_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω012b*Ω212b*np.exp(-2j*ω0*t) + Ω012r*Ω212b*np.exp(+1j*(ω-2*ω0)*t -1j*ϕ) + Ω012b*Ω212r*np.exp(-1j*(ω+2*ω0)*t +1j*ϕ) + Ω012r*Ω212r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
        def H02d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω012b*Ω212b*np.exp(+2j*ω0*t) + Ω012r*Ω212b*np.exp(-1j*(ω-2*ω0)*t +1j*ϕ) + Ω012b*Ω212r*np.exp(+1j*(ω+2*ω0)*t -1j*ϕ) + Ω012r*Ω212r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
        def H11_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω112b**2 + Ω112r**2 + Ω113b**2 + Ω113b*Ω113r*np.exp(-1j*ω*t +1j*ϕ)+ Ω113b*Ω113r*np.exp(+1j*ω*t -1j*ϕ) + Ω113r**2 + Ω112b*Ω112r*np.exp(-1j*ω*t +1j*ϕ)+ Ω112b*Ω112r*np.exp(+1j*ω*t -1j*ϕ))/(-4*self.ΔF) \
                   -(Ω111b**2 + Ω111r**2)/(-4*self.ΔF) 
        def H12_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω112b*Ω212b*np.exp(-1j*ω0*t) + Ω112r*Ω212b*np.exp(+1j*(ω-ω0)*t-1j*ϕ)+ Ω112b*Ω212r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω112r*Ω212r*np.exp(-1j*(ω0)*t) + Ω213b*Ω113b*np.exp(-1j*ω0*t) + Ω113r*Ω213b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω113b*Ω213r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω113r*Ω213r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
        def H12d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω112b*Ω212b*np.exp(+1j*ω0*t) + Ω112r*Ω212b*np.exp(-1j*(ω-ω0)*t+1j*ϕ)+ Ω112b*Ω212r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω112r*Ω212r*np.exp(+1j*(ω0)*t) + Ω213b*Ω113b*np.exp(+1j*ω0*t) + Ω113r*Ω213b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω113b*Ω213r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω113r*Ω213r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
        def H13_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω113b*Ω313b*np.exp(-2j*ω0*t) +Ω113r*Ω313b*np.exp(+1j*(ω-2*ω0)*t+1j*ϕ) +Ω113b*Ω313r*np.exp(-1j*(ω+2*ω0)*t-1j*ϕ) +Ω113r*Ω313r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
        def H13d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω113b*Ω313b*np.exp(+2j*ω0*t) +Ω113r*Ω313b*np.exp(-1j*(ω-2*ω0)*t-1j*ϕ) +Ω113b*Ω313r*np.exp(+1j*(ω+2*ω0)*t+1j*ϕ) +Ω113r*Ω313r*np.exp(+2j*ω0*t) )/(-4*self.ΔF)
        
        def H22_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω212b**2 + Ω212b*Ω212r*np.exp(-1j*ω*t+1j*ϕ) + Ω212b*Ω212r*np.exp(1j*ω*t-1j*ϕ) +Ω212r**2 +Ω213b**2 + Ω213b*Ω213r*np.exp(-1j*ω*t+1j*ϕ) + Ω213b*Ω213r*np.exp(1j*ω*t-1j*ϕ) + Ω213r**2 +Ω214b**2 + Ω214b*Ω214r*np.exp(-1j*ω*t+1j*ϕ) + Ω214b*Ω214r*np.exp(1j*ω*t-1j*ϕ) +Ω214r**2)/(-4*self.ΔF)
        def H23_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω213b*Ω313b*np.exp(-1j*ω0*t) + Ω213r*Ω313b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω213b*Ω313r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω213r*Ω313r*np.exp(-1j*(ω0)*t) +Ω214b*Ω314b*np.exp(-1j*ω0*t) + Ω214r*Ω314b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω214b*Ω314r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω214r*Ω314r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
        def H23d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω213b*Ω313b*np.exp(+1j*ω0*t) + Ω213r*Ω313b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω213b*Ω313r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω213r*Ω313r*np.exp(+1j*(ω0)*t) +Ω214b*Ω314b*np.exp(+1j*ω0*t) + Ω214r*Ω314b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω214b*Ω314r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω214r*Ω314r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
        def H24_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω214b*Ω414b*np.exp(-2j*ω0*t) + Ω214r*Ω414b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) + Ω214b*Ω414r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)+ Ω214r*Ω414r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
        def H24d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω214b*Ω414b*np.exp(+2j*ω0*t) + Ω214r*Ω414b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) + Ω214b*Ω414r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)+ Ω214r*Ω414r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
        def H33_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω313b**2 +Ω313b*Ω313r*np.exp(-1j*ω*t+1j*ϕ) +Ω313b*Ω313r*np.exp(+1j*ω*t-1j*ϕ) +Ω313r**2 +Ω314b**2 +Ω314b*Ω314r*np.exp(+1j*ω*t-1j*ϕ) +Ω314b*Ω314r*np.exp(-1j*ω*t+1j*ϕ) +Ω314r**2 +Ω315b**2 +Ω315b*Ω315r*np.exp(-1j*ω*t+1j*ϕ) +Ω315b*Ω315r*np.exp(+1j*ω*t-1j*ϕ) +Ω315r**2)/(-4*self.ΔF)
        def H34_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω314b*Ω414b*np.exp(-1j*ω0*t) +Ω314r*Ω414b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω314b*Ω414r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω314r*Ω414r*np.exp(-1j*(ω0)*t) +Ω315b*Ω415b*np.exp(-1j*ω0*t) +Ω315r*Ω415b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω315b*Ω415r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω315r*Ω415r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
        def H34d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω314b*Ω414b*np.exp(+1j*ω0*t) +Ω314r*Ω414b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω314b*Ω414r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω314r*Ω414r*np.exp(+1j*(ω0)*t) +Ω315b*Ω415b*np.exp(+1j*ω0*t) +Ω315r*Ω415b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω315b*Ω415r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω315r*Ω415r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
        def H35_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω315b*Ω515b*np.exp(-2j*ω0*t) +Ω315r*Ω515b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω315b*Ω515r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)  +Ω315r*Ω515r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
        def H35d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω315b*Ω515b*np.exp(+2j*ω0*t) +Ω315r*Ω515b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω315b*Ω515r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)  +Ω315r*Ω515r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
        def H44_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω414b**2 +Ω414b*Ω414r*np.exp(-1j*ω*t+1j*ϕ) +Ω414b*Ω414r*np.exp(+1j*ω*t-1j*ϕ)+Ω414r**2 +Ω415b**2 +Ω415b*Ω415r*np.exp(+1j*ω*t-1j*ϕ) +Ω415b*Ω415r*np.exp(-1j*ω*t+1j*ϕ) + Ω415r**2)/(-4*self.ΔF)\
                   -(Ω416b**2 + Ω416r**2)/(-4*self.ΔF) 
        def H45_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω415b*Ω515b*np.exp(-1j*ω0*t) + Ω415r*Ω515b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω415r*Ω515r*np.exp(-1j*(ω0)*t) + Ω415b*Ω515r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.ΔF)\
                   -(Ω416b*Ω516b*np.exp(-1j*ω0*t) + Ω416r*Ω516b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω416r*Ω516r*np.exp(-1j*(ω0)*t) + Ω416b*Ω516r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.ΔF)
        def H45d_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω415b*Ω515b*np.exp(+1j*ω0*t) + Ω415r*Ω515b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω415r*Ω515r*np.exp(+1j*(ω0)*t) + Ω415b*Ω515r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.ΔF)\
                   -(Ω416b*Ω516b*np.exp(+1j*ω0*t) + Ω416r*Ω516b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω416r*Ω516r*np.exp(+1j*(ω0)*t) + Ω416b*Ω516r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.ΔF)
        def H55_tf(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω515b**2 + Ω515b*Ω515r*np.exp(-1j*ω*t+1j*ϕ) + Ω515b*Ω515r*np.exp(+1j*ω*t-1j*ϕ) +Ω515r**2)/(-4*self.ΔF) \
                   -(Ω516b**2 + Ω516r**2 + Ω516r*Ω516b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)) + Ω517b**2 + Ω517r**2 + Ω517r*Ω517b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)))/(-4*self.ΔF)
        
        #  counter rotating terms
        ϕ = -ϕ    
        def H00_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06bc**2 + Ω06bc*Ω06rc*np.exp(1j*ω*t + 1j*ϕ)+ Ω06bc*Ω06rc*np.exp(-1j*ω*t - 1j*ϕ) + Ω06rc**2)/(-4*self.Δc)
        def H01_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06bc*Ω16bc*np.exp(-1j*ω0*t) + Ω06rc*Ω16bc*np.exp(+1j*(-ω-ω0)*t -1j*ϕ) + Ω06bc*Ω16rc*np.exp(-1j*(-ω+ω0)*t +1j*ϕ) + Ω06rc*Ω16rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
        def H01d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06bc*Ω16bc*np.exp(+1j*ω0*t) + Ω06rc*Ω16bc*np.exp(-1j*(-ω-ω0)*t +1j*ϕ) + Ω06bc*Ω16rc*np.exp(+1j*(-ω+ω0)*t -1j*ϕ) + Ω06rc*Ω16rc*np.exp(+1j*(ω0)*t) )/(-4*self.Δc)
        def H02_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06bc*Ω26bc*np.exp(-2j*ω0*t) + Ω06rc*Ω26bc*np.exp(+1j*(-ω-2*ω0)*t -1j*ϕ) + Ω06bc*Ω26rc*np.exp(-1j*(-ω+2*ω0)*t +1j*ϕ) + Ω06rc*Ω26rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
        def H02d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω06bc*Ω26bc*np.exp(+2j*ω0*t) + Ω06rc*Ω26bc*np.exp(-1j*(-ω-2*ω0)*t +1j*ϕ) + Ω06bc*Ω26rc*np.exp(+1j*(-ω+2*ω0)*t -1j*ϕ) + Ω06rc*Ω26rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

        def H11_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16bc**2 + Ω16rc**2 + Ω17bc**2 + Ω17bc*Ω17rc*np.exp(+1j*ω*t +1j*ϕ)+ Ω17bc*Ω17rc*np.exp(-1j*ω*t -1j*ϕ) + Ω17rc**2 + Ω16bc*Ω16rc*np.exp(1j*ω*t +1j*ϕ)+ Ω16bc*Ω16rc*np.exp(-1j*ω*t -1j*ϕ))/(-4*self.Δc)
        def H12_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16bc*Ω26bc*np.exp(-1j*ω0*t) + Ω16rc*Ω26bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ)+ Ω16bc*Ω26rc*np.exp(-1j*(-ω+ω0)*t +1j*ϕ) + Ω16rc*Ω26rc*np.exp(-1j*(ω0)*t) + Ω27bc*Ω17bc*np.exp(-1j*ω0*t) + Ω17rc*Ω27bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω17bc*Ω27rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω17rc*Ω27rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
        def H12d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω16bc*Ω26bc*np.exp(+1j*ω0*t) + Ω16rc*Ω26bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ)+ Ω16bc*Ω26rc*np.exp(+1j*(-ω+ω0)*t -1j*ϕ) + Ω16rc*Ω26rc*np.exp(+1j*(ω0)*t) + Ω27bc*Ω17bc*np.exp(+1j*ω0*t) + Ω17rc*Ω27bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω17bc*Ω27rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω17rc*Ω27rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
        def H13_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω17bc*Ω37bc*np.exp(-2j*ω0*t) +Ω17rc*Ω37bc*np.exp(+1j*(-ω-2*ω0)*t+1j*ϕ) +Ω17bc*Ω37rc*np.exp(-1j*(-ω+2*ω0)*t-1j*ϕ) +Ω17rc*Ω37rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
        def H13d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω17bc*Ω37bc*np.exp(+2j*ω0*t) +Ω17rc*Ω37bc*np.exp(-1j*(-ω-2*ω0)*t-1j*ϕ) +Ω17bc*Ω37rc*np.exp(+1j*(-ω+2*ω0)*t+1j*ϕ) +Ω17rc*Ω37rc*np.exp(+2j*ω0*t) )/(-4*self.Δc)

        def H22_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω26bc**2 + Ω26bc*Ω26rc*np.exp(1j*ω*t+1j*ϕ) + Ω26bc*Ω26rc*np.exp(-1j*ω*t-1j*ϕ) +Ω26rc**2 +Ω27bc**2 + Ω27bc*Ω27rc*np.exp(1j*ω*t+1j*ϕ) + Ω27bc*Ω27rc*np.exp(-1j*ω*t-1j*ϕ) + Ω27rc**2 +Ω28bc**2 + Ω28bc*Ω28rc*np.exp(1j*ω*t+1j*ϕ) + Ω28bc*Ω28rc*np.exp(-1j*ω*t-1j*ϕ) +Ω28rc**2)/(-4*self.Δc)
        def H23_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω27bc*Ω37bc*np.exp(-1j*ω0*t) + Ω27rc*Ω37bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω27bc*Ω37rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω27rc*Ω37rc*np.exp(-1j*(ω0)*t) +Ω28bc*Ω38bc*np.exp(-1j*ω0*t) + Ω28rc*Ω38bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω28bc*Ω38rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω28rc*Ω38rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
        def H23d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω27bc*Ω37bc*np.exp(+1j*ω0*t) + Ω27rc*Ω37bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω27bc*Ω37rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω27rc*Ω37rc*np.exp(+1j*(ω0)*t) +Ω28bc*Ω38bc*np.exp(+1j*ω0*t) + Ω28rc*Ω38bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω28bc*Ω38rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω28rc*Ω38rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
        def H24_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω28bc*Ω48bc*np.exp(-2j*ω0*t) + Ω28rc*Ω48bc*np.exp(+1j*(-ω-2*ω0)*t-1j*ϕ) + Ω28bc*Ω48rc*np.exp(-1j*(-ω+2*ω0)*t+1j*ϕ)+ Ω28rc*Ω48rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
        def H24d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω28bc*Ω48bc*np.exp(+2j*ω0*t) + Ω28rc*Ω48bc*np.exp(-1j*(-ω-2*ω0)*t+1j*ϕ) + Ω28bc*Ω48rc*np.exp(+1j*(-ω+2*ω0)*t-1j*ϕ)+ Ω28rc*Ω48rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

        def H33_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω37bc**2 +Ω37bc*Ω37rc*np.exp(1j*ω*t+1j*ϕ) +Ω37bc*Ω37rc*np.exp(-1j*ω*t-1j*ϕ) +Ω37rc**2 +Ω38bc**2 +Ω38bc*Ω38rc*np.exp(-1j*ω*t-1j*ϕ) +Ω38bc*Ω38rc*np.exp(1j*ω*t+1j*ϕ) +Ω38rc**2 +Ω39bc**2 +Ω39bc*Ω39rc*np.exp(1j*ω*t+1j*ϕ) +Ω39bc*Ω39rc*np.exp(-1j*ω*t-1j*ϕ) +Ω39rc**2)/(-4*self.Δc)
        def H34_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω38bc*Ω48bc*np.exp(-1j*ω0*t) +Ω38rc*Ω48bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω38bc*Ω48rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) +Ω38rc*Ω48rc*np.exp(-1j*(ω0)*t) +Ω39bc*Ω49bc*np.exp(-1j*ω0*t) +Ω39rc*Ω49bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω39bc*Ω49rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) +Ω39rc*Ω49rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
        def H34d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω38bc*Ω48bc*np.exp(+1j*ω0*t) +Ω38rc*Ω48bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω38bc*Ω48rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) +Ω38rc*Ω48rc*np.exp(+1j*(ω0)*t) +Ω39bc*Ω49bc*np.exp(+1j*ω0*t) +Ω39rc*Ω49bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω39bc*Ω49rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) +Ω39rc*Ω49rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
        def H35_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω39bc*Ω59bc*np.exp(-2j*ω0*t) +Ω39rc*Ω59bc*np.exp(+1j*(-ω-2*ω0)*t-1j*ϕ) +Ω39bc*Ω59rc*np.exp(-1j*(-ω+2*ω0)*t+1j*ϕ)  +Ω39rc*Ω59rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
        def H35d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω39bc*Ω59bc*np.exp(+2j*ω0*t) +Ω39rc*Ω59bc*np.exp(-1j*(-ω-2*ω0)*t+1j*ϕ) +Ω39bc*Ω59rc*np.exp(+1j*(-ω+2*ω0)*t-1j*ϕ)  +Ω39rc*Ω59rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

        def H44_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω48bc**2 +Ω48bc*Ω48rc*np.exp(1j*ω*t+1j*ϕ) +Ω48bc*Ω48rc*np.exp(-1j*ω*t-1j*ϕ)+Ω48rc**2 +Ω49bc**2 +Ω49bc*Ω49rc*np.exp(-1j*ω*t-1j*ϕ) +Ω49bc*Ω49rc*np.exp(+1j*ω*t+1j*ϕ) + Ω49rc**2)/(-4*self.Δc)
        def H45_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω49bc*Ω59bc*np.exp(-1j*ω0*t) + Ω49rc*Ω59bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω49rc*Ω59rc*np.exp(-1j*(ω0)*t) + Ω49bc*Ω59rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ))/(-4*self.Δc)
        def H45d_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω49bc*Ω59bc*np.exp(+1j*ω0*t) + Ω49rc*Ω59bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω49rc*Ω59rc*np.exp(+1j*(ω0)*t) + Ω49bc*Ω59rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ))/(-4*self.Δc)
        
        def H55_tc(t,args):
            ω = args['ω']
            ω0 = args['ω0']
            return -(Ω59bc**2 + Ω59bc*Ω59rc*np.exp(1j*ω*t+1j*ϕ) + Ω59bc*Ω59rc*np.exp(-1j*ω*t-1j*ϕ) +Ω59rc**2)/(-4*self.Δc) 
        
#         # F states
        
#         def H00_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω012b**2 + Ω012b*Ω012r*np.exp(-1j*ω*t + 1j*ϕ)+ Ω012b*Ω012r*np.exp(+1j*ω*t - 1j*ϕ) + Ω012r**2)/(-4*self.ΔF)\
#                    -(Ω010b**2 + Ω010r**2 + Ω010r*Ω010b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)) + Ω011b**2 + Ω011r**2 + Ω011r*Ω011b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)))/(-4*self.ΔF)
#         def H01_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω012b*Ω112b*np.exp(-1j*ω0*t) + Ω012r*Ω112b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω012b*Ω112r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω012r*Ω112r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)\
#                    -(Ω011b*Ω111b*np.exp(-1j*ω0*t) + Ω011r*Ω111b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω011b*Ω111r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω011r*Ω111r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
#         def H01d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω012b*Ω112b*np.exp(+1j*ω0*t) + Ω012r*Ω112b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω012b*Ω112r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω012r*Ω112r*np.exp(+1j*(ω0)*t) )/(-4*self.ΔF)\
#                    -(Ω011b*Ω111b*np.exp(+1j*ω0*t) + Ω011r*Ω111b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω011b*Ω111r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω011r*Ω111r*np.exp(+1j*(ω0)*t) )/(-4*self.ΔF)
#         def H02_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω012b*Ω212b*np.exp(-2j*ω0*t) + Ω012r*Ω212b*np.exp(+1j*(ω-2*ω0)*t -1j*ϕ) + Ω012b*Ω212r*np.exp(-1j*(ω+2*ω0)*t +1j*ϕ) + Ω012r*Ω212r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
#         def H02d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω012b*Ω212b*np.exp(+2j*ω0*t) + Ω012r*Ω212b*np.exp(-1j*(ω-2*ω0)*t +1j*ϕ) + Ω012b*Ω212r*np.exp(+1j*(ω+2*ω0)*t -1j*ϕ) + Ω012r*Ω212r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
#         def H11_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω112b**2 + Ω112r**2 + Ω113b**2 + Ω113b*Ω113r*np.exp(-1j*ω*t +1j*ϕ)+ Ω113b*Ω113r*np.exp(+1j*ω*t -1j*ϕ) + Ω113r**2 + Ω112b*Ω112r*np.exp(-1j*ω*t +1j*ϕ)+ Ω112b*Ω112r*np.exp(+1j*ω*t -1j*ϕ))/(-4*self.ΔF) \
#                    -(Ω111b**2 + Ω111r**2)/(-4*self.ΔF) 
#         def H12_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω112b*Ω212b*np.exp(-1j*ω0*t) + Ω112r*Ω212b*np.exp(+1j*(ω-ω0)*t-1j*ϕ)+ Ω112b*Ω212r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω112r*Ω212r*np.exp(-1j*(ω0)*t) + Ω213b*Ω113b*np.exp(-1j*ω0*t) + Ω113r*Ω213b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω113b*Ω213r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω113r*Ω213r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
#         def H12d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω112b*Ω212b*np.exp(+1j*ω0*t) + Ω112r*Ω212b*np.exp(-1j*(ω-ω0)*t+1j*ϕ)+ Ω112b*Ω212r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω112r*Ω212r*np.exp(+1j*(ω0)*t) + Ω213b*Ω113b*np.exp(+1j*ω0*t) + Ω113r*Ω213b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω113b*Ω213r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω113r*Ω213r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
#         def H13_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω113b*Ω313b*np.exp(-2j*ω0*t) +Ω113r*Ω313b*np.exp(+1j*(ω-2*ω0)*t+1j*ϕ) +Ω113b*Ω313r*np.exp(-1j*(ω+2*ω0)*t-1j*ϕ) +Ω113r*Ω313r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
#         def H13d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω113b*Ω313b*np.exp(+2j*ω0*t) +Ω113r*Ω313b*np.exp(-1j*(ω-2*ω0)*t-1j*ϕ) +Ω113b*Ω313r*np.exp(+1j*(ω+2*ω0)*t+1j*ϕ) +Ω113r*Ω313r*np.exp(+2j*ω0*t) )/(-4*self.ΔF)
        
#         def H22_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω212b**2 + Ω212b*Ω212r*np.exp(-1j*ω*t+1j*ϕ) + Ω212b*Ω212r*np.exp(1j*ω*t-1j*ϕ) +Ω212r**2 +Ω213b**2 + Ω213b*Ω213r*np.exp(-1j*ω*t+1j*ϕ) + Ω213b*Ω213r*np.exp(1j*ω*t-1j*ϕ) + Ω213r**2 +Ω214b**2 + Ω214b*Ω214r*np.exp(-1j*ω*t+1j*ϕ) + Ω214b*Ω214r*np.exp(1j*ω*t-1j*ϕ) +Ω214r**2)/(-4*self.ΔF)
#         def H23_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω213b*Ω313b*np.exp(-1j*ω0*t) + Ω213r*Ω313b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω213b*Ω313r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω213r*Ω313r*np.exp(-1j*(ω0)*t) +Ω214b*Ω314b*np.exp(-1j*ω0*t) + Ω214r*Ω314b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω214b*Ω314r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω214r*Ω314r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
#         def H23d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω213b*Ω313b*np.exp(+1j*ω0*t) + Ω213r*Ω313b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω213b*Ω313r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω213r*Ω313r*np.exp(+1j*(ω0)*t) +Ω214b*Ω314b*np.exp(+1j*ω0*t) + Ω214r*Ω314b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω214b*Ω314r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω214r*Ω314r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
#         def H24_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω214b*Ω414b*np.exp(-2j*ω0*t) + Ω214r*Ω414b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) + Ω214b*Ω414r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)+ Ω214r*Ω414r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
#         def H24d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω214b*Ω414b*np.exp(+2j*ω0*t) + Ω214r*Ω414b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) + Ω214b*Ω414r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)+ Ω214r*Ω414r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
#         def H33_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω313b**2 +Ω313b*Ω313r*np.exp(-1j*ω*t+1j*ϕ) +Ω313b*Ω313r*np.exp(+1j*ω*t-1j*ϕ) +Ω313r**2 +Ω314b**2 +Ω314b*Ω314r*np.exp(+1j*ω*t-1j*ϕ) +Ω314b*Ω314r*np.exp(-1j*ω*t+1j*ϕ) +Ω314r**2 +Ω315b**2 +Ω315b*Ω315r*np.exp(-1j*ω*t+1j*ϕ) +Ω315b*Ω315r*np.exp(+1j*ω*t-1j*ϕ) +Ω315r**2)/(-4*self.ΔF)
#         def H34_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω314b*Ω414b*np.exp(-1j*ω0*t) +Ω314r*Ω414b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω314b*Ω414r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω314r*Ω414r*np.exp(-1j*(ω0)*t) +Ω315b*Ω415b*np.exp(-1j*ω0*t) +Ω315r*Ω415b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω315b*Ω415r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω315r*Ω415r*np.exp(-1j*(ω0)*t))/(-4*self.ΔF)
#         def H34d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω314b*Ω414b*np.exp(+1j*ω0*t) +Ω314r*Ω414b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω314b*Ω414r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω314r*Ω414r*np.exp(+1j*(ω0)*t) +Ω315b*Ω415b*np.exp(+1j*ω0*t) +Ω315r*Ω415b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω315b*Ω415r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω315r*Ω415r*np.exp(+1j*(ω0)*t))/(-4*self.ΔF)
#         def H35_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω315b*Ω515b*np.exp(-2j*ω0*t) +Ω315r*Ω515b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω315b*Ω515r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)  +Ω315r*Ω515r*np.exp(-2j*ω0*t))/(-4*self.ΔF)
#         def H35d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω315b*Ω515b*np.exp(+2j*ω0*t) +Ω315r*Ω515b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω315b*Ω515r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)  +Ω315r*Ω515r*np.exp(+2j*ω0*t))/(-4*self.ΔF)
        
#         def H44_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω414b**2 +Ω414b*Ω414r*np.exp(-1j*ω*t+1j*ϕ) +Ω414b*Ω414r*np.exp(+1j*ω*t-1j*ϕ)+Ω414r**2 +Ω415b**2 +Ω415b*Ω415r*np.exp(+1j*ω*t-1j*ϕ) +Ω415b*Ω415r*np.exp(-1j*ω*t+1j*ϕ) + Ω415r**2)/(-4*self.ΔF)\
#                    -(Ω416b**2 + Ω416r**2)/(-4*self.ΔF) 
#         def H45_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω415b*Ω515b*np.exp(-1j*ω0*t) + Ω415r*Ω515b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω415r*Ω515r*np.exp(-1j*(ω0)*t) + Ω415b*Ω515r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.ΔF)\
#                    -(Ω416b*Ω516b*np.exp(-1j*ω0*t) + Ω416r*Ω516b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω416r*Ω516r*np.exp(-1j*(ω0)*t) + Ω416b*Ω516r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.ΔF)
#         def H45d_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω415b*Ω515b*np.exp(+1j*ω0*t) + Ω415r*Ω515b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω415r*Ω515r*np.exp(+1j*(ω0)*t) + Ω415b*Ω515r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.ΔF)\
#                    -(Ω416b*Ω516b*np.exp(+1j*ω0*t) + Ω416r*Ω516b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω416r*Ω516r*np.exp(+1j*(ω0)*t) + Ω416b*Ω516r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.ΔF)
#         def H55_tf(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω515b**2 + Ω515b*Ω515r*np.exp(-1j*ω*t+1j*ϕ) + Ω515b*Ω515r*np.exp(+1j*ω*t-1j*ϕ) +Ω515r**2)/(-4*self.ΔF) \
#                    -(Ω516b**2 + Ω516r**2 + Ω516r*Ω516b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)) + Ω517b**2 + Ω517r**2 + Ω517r*Ω517b*(np.exp(-1j*ω*t) + np.exp(1j*ω*t)))/(-4*self.ΔF)
        
#         #  counter rotating terms
#         ϕ = -ϕ    
#         def H00_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06bc**2 + Ω06bc*Ω06rc*np.exp(1j*ω*t + 1j*ϕ)+ Ω06bc*Ω06rc*np.exp(-1j*ω*t - 1j*ϕ) + Ω06rc**2)/(-4*self.Δc)
#         def H01_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06bc*Ω16bc*np.exp(-1j*ω0*t) + Ω06rc*Ω16bc*np.exp(+1j*(-ω-ω0)*t -1j*ϕ) + Ω06bc*Ω16rc*np.exp(-1j*(-ω+ω0)*t +1j*ϕ) + Ω06rc*Ω16rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
#         def H01d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06bc*Ω16bc*np.exp(+1j*ω0*t) + Ω06rc*Ω16bc*np.exp(-1j*(-ω-ω0)*t +1j*ϕ) + Ω06bc*Ω16rc*np.exp(+1j*(-ω+ω0)*t -1j*ϕ) + Ω06rc*Ω16rc*np.exp(+1j*(ω0)*t) )/(-4*self.Δc)
#         def H02_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06bc*Ω26bc*np.exp(-2j*ω0*t) + Ω06rc*Ω26bc*np.exp(+1j*(-ω-2*ω0)*t -1j*ϕ) + Ω06bc*Ω26rc*np.exp(-1j*(-ω+2*ω0)*t +1j*ϕ) + Ω06rc*Ω26rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
#         def H02d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06bc*Ω26bc*np.exp(+2j*ω0*t) + Ω06rc*Ω26bc*np.exp(-1j*(-ω-2*ω0)*t +1j*ϕ) + Ω06bc*Ω26rc*np.exp(+1j*(-ω+2*ω0)*t -1j*ϕ) + Ω06rc*Ω26rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

#         def H11_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16bc**2 + Ω16rc**2 + Ω17bc**2 + Ω17bc*Ω17rc*np.exp(+1j*ω*t +1j*ϕ)+ Ω17bc*Ω17rc*np.exp(-1j*ω*t -1j*ϕ) + Ω17rc**2 + Ω16bc*Ω16rc*np.exp(1j*ω*t +1j*ϕ)+ Ω16bc*Ω16rc*np.exp(-1j*ω*t -1j*ϕ))/(-4*self.Δc)
#         def H12_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16bc*Ω26bc*np.exp(-1j*ω0*t) + Ω16rc*Ω26bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ)+ Ω16bc*Ω26rc*np.exp(-1j*(-ω+ω0)*t +1j*ϕ) + Ω16rc*Ω26rc*np.exp(-1j*(ω0)*t) + Ω27bc*Ω17bc*np.exp(-1j*ω0*t) + Ω17rc*Ω27bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω17bc*Ω27rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω17rc*Ω27rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
#         def H12d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16bc*Ω26bc*np.exp(+1j*ω0*t) + Ω16rc*Ω26bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ)+ Ω16bc*Ω26rc*np.exp(+1j*(-ω+ω0)*t -1j*ϕ) + Ω16rc*Ω26rc*np.exp(+1j*(ω0)*t) + Ω27bc*Ω17bc*np.exp(+1j*ω0*t) + Ω17rc*Ω27bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω17bc*Ω27rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω17rc*Ω27rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
#         def H13_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω17bc*Ω37bc*np.exp(-2j*ω0*t) +Ω17rc*Ω37bc*np.exp(+1j*(-ω-2*ω0)*t+1j*ϕ) +Ω17bc*Ω37rc*np.exp(-1j*(-ω+2*ω0)*t-1j*ϕ) +Ω17rc*Ω37rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
#         def H13d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω17bc*Ω37bc*np.exp(+2j*ω0*t) +Ω17rc*Ω37bc*np.exp(-1j*(-ω-2*ω0)*t-1j*ϕ) +Ω17bc*Ω37rc*np.exp(+1j*(-ω+2*ω0)*t+1j*ϕ) +Ω17rc*Ω37rc*np.exp(+2j*ω0*t) )/(-4*self.Δc)

#         def H22_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω26bc**2 + Ω26bc*Ω26rc*np.exp(1j*ω*t+1j*ϕ) + Ω26bc*Ω26rc*np.exp(-1j*ω*t-1j*ϕ) +Ω26rc**2 +Ω27bc**2 + Ω27bc*Ω27rc*np.exp(1j*ω*t+1j*ϕ) + Ω27bc*Ω27rc*np.exp(-1j*ω*t-1j*ϕ) + Ω27rc**2 +Ω28bc**2 + Ω28bc*Ω28rc*np.exp(1j*ω*t+1j*ϕ) + Ω28bc*Ω28rc*np.exp(-1j*ω*t-1j*ϕ) +Ω28rc**2)/(-4*self.Δc)
#         def H23_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω27bc*Ω37bc*np.exp(-1j*ω0*t) + Ω27rc*Ω37bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω27bc*Ω37rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω27rc*Ω37rc*np.exp(-1j*(ω0)*t) +Ω28bc*Ω38bc*np.exp(-1j*ω0*t) + Ω28rc*Ω38bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) + Ω28bc*Ω38rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) + Ω28rc*Ω38rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
#         def H23d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω27bc*Ω37bc*np.exp(+1j*ω0*t) + Ω27rc*Ω37bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω27bc*Ω37rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω27rc*Ω37rc*np.exp(+1j*(ω0)*t) +Ω28bc*Ω38bc*np.exp(+1j*ω0*t) + Ω28rc*Ω38bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) + Ω28bc*Ω38rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) + Ω28rc*Ω38rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
#         def H24_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω28bc*Ω48bc*np.exp(-2j*ω0*t) + Ω28rc*Ω48bc*np.exp(+1j*(-ω-2*ω0)*t-1j*ϕ) + Ω28bc*Ω48rc*np.exp(-1j*(-ω+2*ω0)*t+1j*ϕ)+ Ω28rc*Ω48rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
#         def H24d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω28bc*Ω48bc*np.exp(+2j*ω0*t) + Ω28rc*Ω48bc*np.exp(-1j*(-ω-2*ω0)*t+1j*ϕ) + Ω28bc*Ω48rc*np.exp(+1j*(-ω+2*ω0)*t-1j*ϕ)+ Ω28rc*Ω48rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

#         def H33_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω37bc**2 +Ω37bc*Ω37rc*np.exp(1j*ω*t+1j*ϕ) +Ω37bc*Ω37rc*np.exp(-1j*ω*t-1j*ϕ) +Ω37rc**2 +Ω38bc**2 +Ω38bc*Ω38rc*np.exp(-1j*ω*t-1j*ϕ) +Ω38bc*Ω38rc*np.exp(1j*ω*t+1j*ϕ) +Ω38rc**2 +Ω39bc**2 +Ω39bc*Ω39rc*np.exp(1j*ω*t+1j*ϕ) +Ω39bc*Ω39rc*np.exp(-1j*ω*t-1j*ϕ) +Ω39rc**2)/(-4*self.Δc)
#         def H34_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω38bc*Ω48bc*np.exp(-1j*ω0*t) +Ω38rc*Ω48bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω38bc*Ω48rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) +Ω38rc*Ω48rc*np.exp(-1j*(ω0)*t) +Ω39bc*Ω49bc*np.exp(-1j*ω0*t) +Ω39rc*Ω49bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω39bc*Ω49rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ) +Ω39rc*Ω49rc*np.exp(-1j*(ω0)*t))/(-4*self.Δc)
#         def H34d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω38bc*Ω48bc*np.exp(+1j*ω0*t) +Ω38rc*Ω48bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω38bc*Ω48rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) +Ω38rc*Ω48rc*np.exp(+1j*(ω0)*t) +Ω39bc*Ω49bc*np.exp(+1j*ω0*t) +Ω39rc*Ω49bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω39bc*Ω49rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ) +Ω39rc*Ω49rc*np.exp(+1j*(ω0)*t))/(-4*self.Δc)
#         def H35_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω39bc*Ω59bc*np.exp(-2j*ω0*t) +Ω39rc*Ω59bc*np.exp(+1j*(-ω-2*ω0)*t-1j*ϕ) +Ω39bc*Ω59rc*np.exp(-1j*(-ω+2*ω0)*t+1j*ϕ)  +Ω39rc*Ω59rc*np.exp(-2j*ω0*t))/(-4*self.Δc)
#         def H35d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω39bc*Ω59bc*np.exp(+2j*ω0*t) +Ω39rc*Ω59bc*np.exp(-1j*(-ω-2*ω0)*t+1j*ϕ) +Ω39bc*Ω59rc*np.exp(+1j*(-ω+2*ω0)*t-1j*ϕ)  +Ω39rc*Ω59rc*np.exp(+2j*ω0*t))/(-4*self.Δc)

#         def H44_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω48bc**2 +Ω48bc*Ω48rc*np.exp(1j*ω*t+1j*ϕ) +Ω48bc*Ω48rc*np.exp(-1j*ω*t-1j*ϕ)+Ω48rc**2 +Ω49bc**2 +Ω49bc*Ω49rc*np.exp(-1j*ω*t-1j*ϕ) +Ω49bc*Ω49rc*np.exp(+1j*ω*t+1j*ϕ) + Ω49rc**2)/(-4*self.Δc)
#         def H45_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω49bc*Ω59bc*np.exp(-1j*ω0*t) + Ω49rc*Ω59bc*np.exp(+1j*(-ω-ω0)*t-1j*ϕ) +Ω49rc*Ω59rc*np.exp(-1j*(ω0)*t) + Ω49bc*Ω59rc*np.exp(-1j*(-ω+ω0)*t+1j*ϕ))/(-4*self.Δc)
#         def H45d_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω49bc*Ω59bc*np.exp(+1j*ω0*t) + Ω49rc*Ω59bc*np.exp(-1j*(-ω-ω0)*t+1j*ϕ) +Ω49rc*Ω59rc*np.exp(+1j*(ω0)*t) + Ω49bc*Ω59rc*np.exp(+1j*(-ω+ω0)*t-1j*ϕ))/(-4*self.Δc)
        
#         def H55_tc(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω59bc**2 + Ω59bc*Ω59rc*np.exp(1j*ω*t+1j*ϕ) + Ω59bc*Ω59rc*np.exp(-1j*ω*t-1j*ϕ) +Ω59rc**2)/(-4*self.Δc) 

        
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
        
        args = {'ω':self.ω, 'ω0':self.ω0}

        if self.counter_rot == True:
            self.H = [[H00,H00_t],[H01,H01_t],[H01.dag(),H01d_t],[H02,H02_t],[H02.dag(),H02d_t],
                      [H11,H11_t],[H12,H12_t],[H12.dag(),H12d_t],[H13,H13_t],[H13.dag(),H13d_t],
                      [H22,H22_t],[H23,H23_t],[H23.dag(),H23d_t],[H24,H24_t],[H24.dag(),H24d_t],
                      [H33,H33_t],[H34,H34_t],[H34.dag(),H34d_t],[H35,H35_t],[H35.dag(),H35d_t],
                      [H44,H44_t],[H45,H45_t],[H45.dag(),H45d_t],
                      [H55,H55_t],
                      [H00,H00_tf],[H01,H01_tf],[H01.dag(),H01d_tf],[H02,H02_tf],[H02.dag(),H02d_tf],
                      [H11,H11_tf],[H12,H12_tf],[H12.dag(),H12d_tf],[H13,H13_tf],[H13.dag(),H13d_tf],
                      [H22,H22_tf],[H23,H23_tf],[H23.dag(),H23d_tf],[H24,H24_tf],[H24.dag(),H24d_tf],
                      [H33,H33_tf],[H34,H34_tf],[H34.dag(),H34d_tf],[H35,H35_tf],[H35.dag(),H35d_tf],
                      [H44,H44_tf],[H45,H45_tf],[H45.dag(),H45d_tf],
                      [H55,H55_tf],
                      [H00,H00_tc],[H01,H01_tc],[H01.dag(),H01d_tc],[H02,H02_tc],[H02.dag(),H02d_tc],
                      [H11,H11_tc],[H12,H12_tc],[H12.dag(),H12d_tc],[H13,H13_tc],[H13.dag(),H13d_tc],
                      [H22,H22_tc],[H23,H23_tc],[H23.dag(),H23d_tc],[H24,H24_tc],[H24.dag(),H24d_tc],
                      [H33,H33_tc],[H34,H34_tc],[H34.dag(),H34d_tc],[H35,H35_tc],[H35.dag(),H35d_tc],
                      [H44,H44_tc],[H45,H45_tc],[H45.dag(),H45d_tc],
                      [H55,H55_tc]]
            
         
        self.ψ = sesolve(self.H,self.ψ, t, args = args, options=Options(nsteps=1e9)).states

        return    
    
    
    