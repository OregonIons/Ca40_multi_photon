import numpy as np
from qutip import *
from PhotonScatteringFuncs import *
import exp
from scipy.signal import find_peaks
from tqdm.notebook import tqdm
import sympy as sp
from scipy.signal import find_peaks



class sim:
    def __init__(self,
                 transition = '+5/2<->-1/2',
                 Pr = 0.18,
                 w0r = 30e-6,
                 r_sp = 0,
                 r_pi = 0,
                 Pb = 0.18,
                 w0b = 30e-6,
                 b_sp = 1/3,
                 b_pi = 1/3,
                 ω = 2*np.pi*3.71e6,
                 ω0 = 2*np.pi*2.6338*1e6,
                 Δ = -2*np.pi*44e12,
                 Δc = -2*np.pi*658e12,
                 ΔF = -2*np.pi*1322e12,
                 carrier = False,
                 ls_854 = 0,
                 μF = 2.309,
                 PS_power = 2,
                 counter_rot = False,
                 F_states = False,
                 ϕ = 0,
                 ls_order = 2,
                 pred = True,
                 u = 1):
        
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
        self.Δ = Δ
        self.Δc = Δc
        self.ΔF = ΔF
        self.μF = μF
        self.ϕ = ϕ
        self.ls_order = ls_order
        self.pred = pred
        self.u = u
        
        self.counter_rot = counter_rot
        self.F_states = F_states
        
        self.PS_power = PS_power
        
        self.carrier = carrier
        self.ls_854 = ls_854 # magnitude of lightshift on state p12 and lower lying states
        
        self.ω01 = ω0
        self.ω12 = ω0
        self.ω23 = ω0
        self.ω34 = ω0
        self.ω45 = ω0
            
        
        # Data from experiment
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

        path = "\\Users\\Gregory\\multi_photon_simulations\\n_photon\\Sept_25_edits\\higher_order_stark_shifts_2\\"
        # with open("higher_order_stark_shifts_2\\02.txt", "r", encoding="utf-8") as f:
        #     self.δ02_str = f.read()
            
        self.δ02_str = np.load(path + "02.npy", allow_pickle=True) 
        self.δ04_str = np.load(path + "04.npy", allow_pickle=True)  
        self.δ06_str = np.load(path + "06.npy", allow_pickle=True)  
        #self.δ08_str = np.load(path + "08.npy", allow_pickle=True)  
        
        self.δ12_str = np.load(path + "12.npy", allow_pickle=True) 
        self.δ14_str = np.load(path + "14.npy", allow_pickle=True)  
        self.δ16_str = np.load(path + "16.npy", allow_pickle=True)  
        #self.δ18_str = np.load(path + "18.npy", allow_pickle=True)  
        
        self.δ22_str = np.load(path + "22.npy", allow_pickle=True) 
        self.δ24_str = np.load(path + "24.npy", allow_pickle=True)  
        self.δ26_str = np.load(path + "26.npy", allow_pickle=True) 
        #self.δ28_str = np.load(path + "28.npy", allow_pickle=True)  
        
        self.δ32_str = np.load(path + "32.npy", allow_pickle=True) 
        self.δ34_str = np.load(path + "34.npy", allow_pickle=True)  
        self.δ36_str = np.load(path + "36.npy", allow_pickle=True)  
        #self.δ38_str = np.load(path + "38.npy", allow_pickle=True) 
        
        self.δ42_str = np.load(path + "42.npy", allow_pickle=True) 
        self.δ44_str = np.load(path + "44.npy", allow_pickle=True)  
        self.δ46_str = np.load(path + "46.npy", allow_pickle=True) 
        #self.δ48_str = np.load(path + "48.npy", allow_pickle=True)  
        
        self.δ52_str = np.load(path + "52.npy", allow_pickle=True) 
        self.δ54_str = np.load(path + "54.npy", allow_pickle=True)  
        self.δ56_str = np.load(path + "56.npy", allow_pickle=True)  
        #self.δ58_str = np.load(path + "58.npy", allow_pickle=True)  

        return
    
    def get_LS_rabi_frequencies(self, Pg, w0g, g_sp, g_pi):
        g_sm = 1- g_sp-  g_pi
        
        def get_intensity(P, w):
            e = 1.6e-19
            ħ = 1.055e-34
            c = 3e8
            a0 = 5.292e-11
            ϵ0 = 8.85e-12
            μ = 3.283
            
            ci = 2*(P**.5)*e*a0*μ/(w*ħ*((ϵ0*c*np.pi)**.5))
            return ci
        
        cg_sm = get_intensity(Pg*g_sm, w0g)
        cg_pi = get_intensity(Pg*g_pi, w0g)
        cg_sp = get_intensity(Pg*g_sp, w0g)
        
        mu_D52 = mu(3/2,5/2,1,2)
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
         
        self.Ω06g = cg_sm*Ω06CG
        self.Ω16g = cg_pi*Ω16CG
        self.Ω26g = cg_sp*Ω26CG
        
        self.Ω17g = cg_sm*Ω17CG
        self.Ω27g = cg_pi*Ω27CG
        self.Ω37g = cg_sp*Ω37CG
        
        self.Ω28g = cg_sm*Ω28CG
        self.Ω38g = cg_pi*Ω38CG
        self.Ω48g = cg_sp*Ω48CG
        
        return
    
    def get_rabi_frequencies(self):
        self.r_sm = 1 - self.r_sp - self.r_pi
        self.b_sm = 1 - self.b_sp - self.b_pi
        
        def get_intensity(P, w):
            e = 1.6e-19
            ħ = 1.055e-34
            c = 3e8
            a0 = 5.292e-11
            ϵ0 = 8.85e-12
            μ = 3.283
            
            ci = 2*(P**.5)*e*a0*μ/(w*ħ*((ϵ0*c*np.pi)**.5))
            return ci
        
        cr_sm = get_intensity(self.Pr*self.r_sm, self.w0r)
        cr_pi = get_intensity(self.Pr*self.r_pi, self.w0r)
        cr_sp = get_intensity(self.Pr*self.r_sp, self.w0r)
        
        cb_sm = get_intensity(self.Pb*self.b_sm, self.w0b)
        cb_pi = get_intensity(self.Pb*self.b_pi, self.w0b)
        cb_sp = get_intensity(self.Pb*self.b_sp, self.w0b)
               
        mu_D52 = mu(3/2,5/2,1,2)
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
        
        #3d5/2<->F7/2 couplings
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
        
        μF = self.μF
            
        self.Ω010r = cr_sp*Ω010CG*μF/3.283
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

        self.symbols = (Ω06r, Ω16r, Ω26r, Ω17r, Ω27r, Ω37r, Ω28r, Ω38r, Ω48r, Ω39r, Ω49r, Ω59r, 
                        Ω06b, Ω16b, Ω26b, Ω17b, Ω27b, Ω37b, Ω28b, Ω38b, Ω48b, Ω39b, Ω49b, Ω59b, 
                        Ω06rc, Ω16rc, Ω26rc, Ω17rc, Ω27rc, Ω37rc, Ω28rc, Ω38rc, Ω48rc, Ω39rc, Ω49rc, Ω59rc, 
                        Ω06bc, Ω16bc, Ω26bc, Ω17bc, Ω27bc, Ω37bc, Ω28bc, Ω38bc, Ω48bc, Ω39bc, Ω49bc, Ω59bc, 
                        Ω012r, Ω112r, Ω212r, Ω113r, Ω213r, Ω313r, Ω214r, Ω314r, Ω414r, Ω315r, Ω415r, Ω515r, 
                        Ω012b, Ω112b, Ω212b, Ω113b, Ω213b, Ω313b, Ω214b, Ω314b, Ω414b, Ω315b, Ω415b, Ω515b, 
                        Δ, Δc, Δf,ωr, ω0, ω01, ω12, ω23, ω34, ω45)
        
        self.nums= (self.Ω06r, self.Ω16r, self.Ω26r, self.Ω17r, self.Ω27r, self.Ω37r, self.Ω28r, self.Ω38r,  self.Ω48r, self.Ω39r, self.Ω49r, self.Ω59r, 
                    self.Ω06b, self.Ω16b, self.Ω26b, self.Ω17b, self.Ω27b, self.Ω37b, self.Ω28b, self.Ω38b, self.Ω48b, self.Ω39b, self.Ω49b, self.Ω59b, 
                    self.Ω06rc, self.Ω16rc, self.Ω26rc, self.Ω17rc, self.Ω27rc, self.Ω37rc, self.Ω28rc, self.Ω38rc,  self.Ω48rc, self.Ω39rc, self.Ω49rc, self.Ω59rc, 
                    self.Ω06bc, self.Ω16bc, self.Ω26bc, self.Ω17bc, self.Ω27bc, self.Ω37bc, self.Ω28bc, self.Ω38bc, self.Ω48bc, self.Ω39bc, self.Ω49bc, self.Ω59bc, 
                    self.Ω012r, self.Ω112r, self.Ω212r, self.Ω113r, self.Ω213r, self.Ω313r, self.Ω214r, self.Ω314r,  self.Ω414r, self.Ω315r, self.Ω415r, self.Ω515r, 
                    self.Ω012b, self.Ω112b, self.Ω212b, self.Ω113b, self.Ω213b, self.Ω313b, self.Ω214b, self.Ω314b,  self.Ω414b, self.Ω315b, self.Ω415b, self.Ω515b,
                    self.Δ, self.Δc, self.ΔF, self.ω, self.ω0, self.ω01, self.ω12, self.ω23, self.ω34, self.ω45)  
        return
        
            
    def simulate(self, t):
        
        # print(self.Ω06r)
        
        self.ψ = basis(6,0)
        
        self.get_rabi_frequencies()
        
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

        ϕ = self.ϕ
        
        # normal terms
        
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

        
        
#         # testing the Hamiltonian
        
#         def H00_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06b**2 + Ω06b*Ω06r*np.exp(-1j*ω*t + 1j*ϕ)+ Ω06b*Ω06r*np.exp(+1j*ω*t - 1j*ϕ) + Ω06r**2)/(-4*self.Δ)
#         def H01_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06b*Ω16b*np.exp(-1j*ω0*t) + Ω06r*Ω16b*np.exp(+1j*(ω-ω0)*t -1j*ϕ) + Ω06b*Ω16r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω06r*Ω16r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
#         def H01d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06b*Ω16b*np.exp(+1j*ω0*t) + Ω06r*Ω16b*np.exp(-1j*(ω-ω0)*t +1j*ϕ) + Ω06b*Ω16r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω06r*Ω16r*np.exp(+1j*(ω0)*t) )/(-4*self.Δ)
#         def H02_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06b*Ω26b*np.exp(-2j*ω0*t) + Ω06r*Ω26b*np.exp(+1j*(ω-2*ω0)*t -1j*ϕ) + Ω06b*Ω26r*np.exp(-1j*(ω+2*ω0)*t +1j*ϕ) + Ω06r*Ω26r*np.exp(-2j*ω0*t))/(-4*self.Δ)
#         def H02d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω06b*Ω26b*np.exp(+2j*ω0*t) + Ω06r*Ω26b*np.exp(-1j*(ω-2*ω0)*t +1j*ϕ) + Ω06b*Ω26r*np.exp(+1j*(ω+2*ω0)*t -1j*ϕ) + Ω06r*Ω26r*np.exp(+2j*ω0*t))/(-4*self.Δ)
        
#         def H11_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16b**2 + Ω16r**2 + Ω17b**2 + Ω17b*Ω17r*np.exp(-1j*ω*t +1j*ϕ)+ Ω17b*Ω17r*np.exp(+1j*ω*t -1j*ϕ) + Ω17r**2 + Ω16b*Ω16r*np.exp(-1j*ω*t +1j*ϕ)+ Ω16b*Ω16r*np.exp(+1j*ω*t -1j*ϕ))/(-4*self.Δ) 
#         def H12_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16b*Ω26b*np.exp(-1j*ω0*t) + Ω16r*Ω26b*np.exp(+1j*(ω-ω0)*t-1j*ϕ)+ Ω16b*Ω26r*np.exp(-1j*(ω+ω0)*t +1j*ϕ) + Ω16r*Ω26r*np.exp(-1j*(ω0)*t) + Ω27b*Ω17b*np.exp(-1j*ω0*t) + Ω17r*Ω27b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω17b*Ω27r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω17r*Ω27r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
#         def H12d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω16b*Ω26b*np.exp(+1j*ω0*t) + Ω16r*Ω26b*np.exp(-1j*(ω-ω0)*t+1j*ϕ)+ Ω16b*Ω26r*np.exp(+1j*(ω+ω0)*t -1j*ϕ) + Ω16r*Ω26r*np.exp(+1j*(ω0)*t) + Ω27b*Ω17b*np.exp(+1j*ω0*t) + Ω17r*Ω27b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω17b*Ω27r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω17r*Ω27r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
#         def H13_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω17b*Ω37b*np.exp(-2j*ω0*t) +Ω17r*Ω37b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω17b*Ω37r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ) +Ω17r*Ω37r*np.exp(-2j*ω0*t))/(-4*self.Δ)
#         def H13d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω17b*Ω37b*np.exp(+2j*ω0*t) +Ω17r*Ω37b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω17b*Ω37r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ) +Ω17r*Ω37r*np.exp(+2j*ω0*t) )/(-4*self.Δ)
        
#         def H22_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω26b**2 + Ω26b*Ω26r*np.exp(-1j*ω*t+1j*ϕ) + Ω26b*Ω26r*np.exp(1j*ω*t-1j*ϕ) +Ω26r**2 +Ω27b**2 + Ω27b*Ω27r*np.exp(-1j*ω*t+1j*ϕ) + Ω27b*Ω27r*np.exp(1j*ω*t-1j*ϕ) + Ω27r**2 +Ω28b**2 + Ω28b*Ω28r*np.exp(-1j*ω*t+1j*ϕ) + Ω28b*Ω28r*np.exp(1j*ω*t-1j*ϕ) +Ω28r**2)/(-4*self.Δ)  - self.ls_854
#         def H23_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω27b*Ω37b*np.exp(-1j*ω0*t) + Ω27r*Ω37b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω27b*Ω37r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω27r*Ω37r*np.exp(-1j*(ω0)*t) +Ω28b*Ω38b*np.exp(-1j*ω0*t) + Ω28r*Ω38b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) + Ω28b*Ω38r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) + Ω28r*Ω38r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
#         def H23d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω27b*Ω37b*np.exp(+1j*ω0*t) + Ω27r*Ω37b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω27b*Ω37r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω27r*Ω37r*np.exp(+1j*(ω0)*t) +Ω28b*Ω38b*np.exp(+1j*ω0*t) + Ω28r*Ω38b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) + Ω28b*Ω38r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) + Ω28r*Ω38r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
#         def H24_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω28b*Ω48b*np.exp(-2j*ω0*t) + Ω28r*Ω48b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) + Ω28b*Ω48r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)+ Ω28r*Ω48r*np.exp(-2j*ω0*t))/(-4*self.Δ)
#         def H24d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω28b*Ω48b*np.exp(+2j*ω0*t) + Ω28r*Ω48b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) + Ω28b*Ω48r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)+ Ω28r*Ω48r*np.exp(+2j*ω0*t))/(-4*self.Δ)
        
#         def H33_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω37b**2 +Ω37b*Ω37r*np.exp(-1j*ω*t+1j*ϕ) +Ω37b*Ω37r*np.exp(+1j*ω*t-1j*ϕ) +Ω37r**2 +Ω38b**2 +Ω38b*Ω38r*np.exp(+1j*ω*t-1j*ϕ) +Ω38b*Ω38r*np.exp(-1j*ω*t+1j*ϕ) +Ω38r**2 +Ω39b**2 +Ω39b*Ω39r*np.exp(-1j*ω*t+1j*ϕ) +Ω39b*Ω39r*np.exp(+1j*ω*t-1j*ϕ) +Ω39r**2)/(-4*self.Δ) - 3*self.ls_854
#         def H34_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω38b*Ω48b*np.exp(-1j*ω0*t) +Ω38r*Ω48b*np.exp(1j*(ω-ω0)*t-1j*ϕ) +Ω38b*Ω48r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω38r*Ω48r*np.exp(-1j*(ω0)*t) +Ω39b*Ω49b*np.exp(-1j*ω0*t) +Ω39r*Ω49b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω39b*Ω49r*np.exp(-1j*(ω+ω0)*t+1j*ϕ) +Ω39r*Ω49r*np.exp(-1j*(ω0)*t))/(-4*self.Δ)
#         def H34d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω38b*Ω48b*np.exp(+1j*ω0*t) +Ω38r*Ω48b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω38b*Ω48r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω38r*Ω48r*np.exp(+1j*(ω0)*t) +Ω39b*Ω49b*np.exp(+1j*ω0*t) +Ω39r*Ω49b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω39b*Ω49r*np.exp(+1j*(ω+ω0)*t-1j*ϕ) +Ω39r*Ω49r*np.exp(+1j*(ω0)*t))/(-4*self.Δ)
#         def H35_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω39b*Ω59b*np.exp(-2j*ω0*t) +Ω39r*Ω59b*np.exp(+1j*(ω-2*ω0)*t-1j*ϕ) +Ω39b*Ω59r*np.exp(-1j*(ω+2*ω0)*t+1j*ϕ)  +Ω39r*Ω59r*np.exp(-2j*ω0*t))/(-4*self.Δ)
#         def H35d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω39b*Ω59b*np.exp(+2j*ω0*t) +Ω39r*Ω59b*np.exp(-1j*(ω-2*ω0)*t+1j*ϕ) +Ω39b*Ω59r*np.exp(+1j*(ω+2*ω0)*t-1j*ϕ)  +Ω39r*Ω59r*np.exp(+2j*ω0*t))/(-4*self.Δ)
        
#         def H44_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω48b**2 +Ω48b*Ω48r*np.exp(-1j*ω*t+1j*ϕ) +Ω48b*Ω48r*np.exp(+1j*ω*t-1j*ϕ)+Ω48r**2 +Ω49b**2 +Ω49b*Ω49r*np.exp(+1j*ω*t-1j*ϕ) +Ω49b*Ω49r*np.exp(-1j*ω*t+1j*ϕ) + Ω49r**2)/(-4*self.Δ) - 6*self.ls_854 
#         def H45_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω49b*Ω59b*np.exp(-1j*ω0*t) + Ω49r*Ω59b*np.exp(+1j*(ω-ω0)*t-1j*ϕ) +Ω49r*Ω59r*np.exp(-1j*(ω0)*t) + Ω49b*Ω59r*np.exp(-1j*(ω+ω0)*t+1j*ϕ))/(-4*self.Δ)
#         def H45d_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω49b*Ω59b*np.exp(+1j*ω0*t) + Ω49r*Ω59b*np.exp(-1j*(ω-ω0)*t+1j*ϕ) +Ω49r*Ω59r*np.exp(+1j*(ω0)*t) + Ω49b*Ω59r*np.exp(+1j*(ω+ω0)*t-1j*ϕ))/(-4*self.Δ)
#         def H55_t(t,args):
#             ω = args['ω']
#             ω0 = args['ω0']
#             return -(Ω59b**2 + Ω59b*Ω59r*np.exp(-1j*ω*t+1j*ϕ) + Ω59b*Ω59r*np.exp(+1j*ω*t-1j*ϕ) +Ω59r**2)/(-4*self.Δ) - 10*self.ls_854

        
        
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
        
        args = {'ω':self.ω, 'ω0':self.ω0}
        
        if not self.counter_rot and not self.F_states:
        
            self.H = [[H00,H00_t],[H01,H01_t],[H01.dag(),H01d_t],[H02,H02_t],[H02.dag(),H02d_t],
                      [H11,H11_t],[H12,H12_t],[H12.dag(),H12d_t],[H13,H13_t],[H13.dag(),H13d_t],
                      [H22,H22_t],[H23,H23_t],[H23.dag(),H23d_t],[H24,H24_t],[H24.dag(),H24d_t],
                      [H33,H33_t],[H34,H34_t],[H34.dag(),H34d_t],[H35,H35_t],[H35.dag(),H35d_t],
                      [H44,H44_t],[H45,H45_t],[H45.dag(),H45d_t],
                      [H55,H55_t]]
        
        

        if self.counter_rot and not self.F_states:
            self.H = [[H00,H00_t],[H01,H01_t],[H01.dag(),H01d_t],[H02,H02_t],[H02.dag(),H02d_t],
                      [H11,H11_t],[H12,H12_t],[H12.dag(),H12d_t],[H13,H13_t],[H13.dag(),H13d_t],
                      [H22,H22_t],[H23,H23_t],[H23.dag(),H23d_t],[H24,H24_t],[H24.dag(),H24d_t],
                      [H33,H33_t],[H34,H34_t],[H34.dag(),H34d_t],[H35,H35_t],[H35.dag(),H35d_t],
                      [H44,H44_t],[H45,H45_t],[H45.dag(),H45d_t],
                      [H55,H55_t],
                      [H00,H00_tc],[H01,H01_tc],[H01.dag(),H01d_tc],[H02,H02_tc],[H02.dag(),H02d_tc],
                      [H11,H11_tc],[H12,H12_tc],[H12.dag(),H12d_tc],[H13,H13_tc],[H13.dag(),H13d_tc],
                      [H22,H22_tc],[H23,H23_tc],[H23.dag(),H23d_tc],[H24,H24_tc],[H24.dag(),H24d_tc],
                      [H33,H33_tc],[H34,H34_tc],[H34.dag(),H34d_tc],[H35,H35_tc],[H35.dag(),H35d_tc],
                      [H44,H44_tc],[H45,H45_tc],[H45.dag(),H45d_tc],
                      [H55,H55_tc]]
            
        if not self.counter_rot and self.F_states:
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
                      [H55,H55_tf]]
            
        if self.counter_rot and self.F_states:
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
    

    def spectroscopy(self, w0, wf, t_int):
        #if self.transition == '+5/2<->-3/2':
            #t_int = t_int*5
        self.ws = np.linspace(w0, wf, self.nres)
        self.y = np.array(())
        t = np.linspace(0,t_int,2)
        with tqdm(total= self.nres, desc="spectroscopy, Pb = " + str(round(self.Pb*1e3,2)) + ' mW') as pbar_spc:
            for w in self.ws:
                pbar_spc.update(1)
                self.ω = w
                self.simulate(t)
                self.get_populations()
                if self.transition == '+5/2<->-1/2' and self.ls_854 == 0:
                    self.y = np.append(self.y, self.m12[-1])
                if self.transition == '+5/2<->-3/2':
                    self.y = np.append(self.y, self.m32[-1])
                if self.ls_854 != 0:
                    self.y = np.append(self.y, 1-self.p52[-1])
        
        h = max(self.y)
        x0 = self.ws[np.abs(self.y - h).argmin()] + 1e-6
        hlfm = np.abs(self.ws[np.abs(self.y - h/2).argmin()] - x0)
        w0 = 1.5/hlfm
        p0 = [h,x0,w0]

        self.p, self.fit_res, self.err = exp.fitSinc(self.ws, self.y, p0)
        self.w_num = self.p[1]    
        
        return    
    
    def power_scaling(self, Pb_bank, getf = False):
        self.m = len(Pb_bank)
        self.analytics(Pb_bank, getf = getf)
        
        self.w_num_bank = np.array(())
        self.δw_num_bank = np.array(())
        
        self.Ω4_num_bank = np.array(())
        self.δΩ4_num_bank = np.array(())
        
        self.p52_bank = []
        self.p32_bank = []
        self.p12_bank = []
        self.m12_bank = []
        self.m32_bank = []
        self.m52_bank = []
        self.t_bank = []
        self.w_bank = []
        self.y_bank = []
        self.res_fits = []
        self.flop_fits = []
        
        with tqdm(total= len(Pb_bank), desc="power scan progress") as pbar_pwr:
            for i in range(len(Pb_bank)):

                self.Pb = Pb_bank[i]

                rng = (1.5*self.Pb**(2))*2*np.pi*1e6
                rng = (2**5)*self.Ω4[i]/12
                self.nres = 15
                
                if self.transition == '+5/2<->-3/2':
                    rng = 2*(2**5)*self.Ω6[i]/15
                    self.nres = 40
                if self.ls_854 != 0:
                    self.nres = 40
                    rng = (2**5)*self.Ω4[i]/5
                    
                if self.transition == '+5/2<->-1/2' and self.ls_854 == 0:
                    self.spectroscopy(self.wr[i] - rng, self.wr[i] + rng,.8*np.pi/(self.Ω4[i]-self.Ω46[i]))
                if self.transition == '+5/2<->-1/2' and self.ls_854 != 0:
                    self.spectroscopy(2*np.pi*2.4*1e6 - rng, 2*np.pi*2.4*1e6 + rng,.8*np.pi/self.Ω4[i])
                if self.transition == '+5/2<->-3/2':
                    self.spectroscopy(self.wr[i] - rng*2, self.wr[i] + rng,abs(.8*np.pi/self.Ω6[i]))
                    
                self.ω = self.w_num
                self.w_num_bank = np.append(self.w_num_bank, self.w_num)
                self.δw_num_bank = np.append(self.δw_num_bank, self.err[1])
                self.t = np.linspace(0, np.abs(4*np.pi/self.Ω4[i]), 1000)
                if self.transition == '+5/2<->-3/2':
                    self.t = np.linspace(0, np.abs(4*np.pi/self.Ω6[i]), 1000)
                    
                
                self.simulate(self.t)
                self.get_populations()
                
                p0 = [(1*np.abs(np.pi/(self.Ω4[i]-self.Ω46[i]))), 0,1]
                if self.transition == '+5/2<->-1/2':
                    peaks, _ = find_peaks(self.m12,height=.9)
                    p0 = [self.t[peaks[0]], 0,1]
                
                if self.transition == '+5/2<->-3/2':
                    p0 = [abs(1*np.pi/self.Ω6[i]), 0,1]
                    peaks, _ = find_peaks(self.m32,height=.9)
                    # print(peaks)
                    # print(self.t[peaks])
                    # print(self.t[peaks[0]])
                    p0 = [self.t[peaks[0]], 0,1]
                    # p0 = [-np.pi/self.Ω4[i], 0,1]
                    
                if self.ls_854 != 0:
                    p0 = [-3.3*np.pi/self.Ω4[i], 0,1]
                    peaks, _ = find_peaks(1-self.p52,height=.8)
                    p0 = [self.t[peaks[0]], 0,1]
                    
                bnds = [(10e-9,-.1,.6),(100000e-6,.1,1)]

                

                p,fit,error = exp.fitSinFull(self.t,self.m12,p0,bnds)
                
                if self.transition == '+5/2<->-3/2':
                    p,fit,error = exp.fitSinFull(self.t,self.m32,p0,bnds)

                if self.ls_854 != 0:
                    p,fit,error = exp.fitSinFull(self.t,1 - self.p52,p0,bnds)
                    
                    
                self.p52_bank.append(self.p52)
                self.p32_bank.append(self.p32)
                self.p12_bank.append(self.p12)
                self.m12_bank.append(self.m12)
                self.m32_bank.append(self.m32)
                self.m52_bank.append(self.m52)
                self.t_bank.append(self.t)
                self.w_bank.append(self.ws)
                self.y_bank.append(self.y)
                self.res_fits.append(self.fit_res)

                self.flop_fits.append(fit)
                self.Ω4_num_bank = np.append(self.Ω4_num_bank, p[0])
                self.δΩ4_num_bank = np.append(self.δΩ4_num_bank, error[0])
                pbar_pwr.update(1)
            
        return
        
    def calc_lightshifts(self, getf = False):
        if getf:
            self.get_f()    
            
        w_bank = np.linspace(3.55, 3.8, 150)*2*np.pi*1e6
        w_bank = np.linspace(3.55, 3.8, 1)*2*np.pi*1e6
        
        if self.transition == '+5/2<->-3/2':
            w_bank = np.linspace(3.25, 3.38, 150)*2*np.pi*1e6
            
            
        w_fin_bank = np.array(())

        for w in w_bank:
            self.ω = w
            
            if not self.pred:
                self.ω = self.w_num_bank[np.where(self.P_bank == self.Pb)[0][0]]
                
            
            δ02 = np.sum(self.f02(*self.nums))
            if self.F_states:
                δ02 = δ02 +(self.Ω010b**2 + self.Ω010r**2 + self.Ω011b**2 + self.Ω011r**2 + self.Ω011b**2 + self.Ω011r**2)/(4*self.ΔF)
            δ04 = np.sum(self.f04(*self.nums)) 
            δ06 = np.sum(self.f06(*self.nums))
            # δ08 = np.sum(self.f08(*self.nums))

            δ12 = np.sum(self.f12(*self.nums)) #
            if self.F_states:
                δ12 = δ12 + (self.Ω111b**2 + self.Ω111r**2 + self.Ω112b**2 + self.Ω112r**2 + self.Ω113b**2 + self.Ω113r**2)/(4*self.ΔF)
            δ14 = np.sum(self.f14(*self.nums))
            δ16 = np.sum(self.f16(*self.nums))
            # δ18 = np.sum(self.f18(*self.nums))

            δ22 = np.sum(self.f22(*self.nums)) #
            if self.F_states:
                δ22 = δ22 +(self.Ω212b**2 + self.Ω212r**2 + self.Ω213b**2 + self.Ω213r**2 + self.Ω214b**2 + self.Ω214r**2)/(4*self.ΔF)
            δ24 = np.sum(self.f24(*self.nums))
            δ26 = np.sum(self.f26(*self.nums))
            # δ28 = np.sum(self.f28(*self.nums))

            δ32 = np.sum(self.f32(*self.nums)) #
            if self.F_states:
                δ32 = δ32 +(self.Ω313b**2 + self.Ω313r**2 + self.Ω314b**2 + self.Ω314r**2 + self.Ω315b**2 + self.Ω315r**2)/(4*self.ΔF)
            δ34 = np.sum(self.f34(*self.nums))
            δ36 = np.sum(self.f36(*self.nums))
            # δ38 = np.sum(self.f38(*self.nums))

            δ42 = np.sum(self.f42(*self.nums)) #
            if self.F_states:
                δ42 = δ42 +(self.Ω414b**2 + self.Ω414r**2 + self.Ω415b**2 + self.Ω415r**2 + self.Ω416b**2 + self.Ω416r**2)/(4*self.ΔF)
            δ44 = np.sum(self.f44(*self.nums))
            δ46 = np.sum(self.f46(*self.nums))
            # δ48 = np.sum(self.f48(*self.nums))

            δ52 = np.sum(self.f52(*self.nums)) #
            if self.F_states:
                δ52 = δ52 +(self.Ω515b**2 + self.Ω515r**2 + self.Ω516b**2 + self.Ω516r**2 + self.Ω517b**2 + self.Ω517r**2)/(4*self.ΔF)
            δ54 = np.sum(self.f54(*self.nums))
            δ56 = np.sum(self.f56(*self.nums))
            # δ58 = np.sum(self.f58(*self.nums))



            
            if self.ls_order == 0:
                δ0 = 0
                δ1 = 0 
                δ2 = 0
                δ3 = 0
                δ4 = 0
                δ5 = 0

            if self.ls_order == 2:
                δ0 = δ02
                δ1 = δ12 
                δ2 = δ22
                δ3 = δ32
                δ4 = δ42
                δ5 = δ52
                
            if self.ls_order == 4:
                δ0 = δ02 + δ04
                δ1 = δ12 + δ14 
                δ2 = δ22 + δ24
                δ3 = δ32 + δ34
                δ4 = δ42 + δ44
                δ5 = δ52 + δ54
                
            if self.ls_order == 6:
                δ0 = δ02 + δ04 + δ06
                δ1 = δ12 + δ14 + δ16 
                δ2 = δ22 + δ24 + δ26
                δ3 = δ32 + δ34 + δ36
                δ4 = δ42 + δ44 + δ46
                δ5 = δ52 + δ54 + δ56
                
            if self.ls_order == 8:
                δ0 = δ02 + δ04 + δ06 + δ08
                δ1 = δ12 + δ14 + δ16 + δ18 
                δ2 = δ22 + δ24 + δ26 + δ28
                δ3 = δ32 + δ34 + δ36 + δ38
                δ4 = δ42 + δ44 + δ46 + δ48
                δ5 = δ52 + δ54 + δ56 + δ58
                
            wr = 3*self.ω0/2 + δ0/2 - δ3/2
            
            if self.transition == '+5/2<->-3/2':
                wr = 4*self.ω0/3 + δ0/3 - δ4/3

            w_fin_bank = np.append(w_fin_bank, wr)
            
        
        ind = np.argmin(np.abs(w_bank - w_fin_bank))
        
        self.ω = w_bank[ind]
        
        if not self.pred:
            self.ω = self.w_num_bank[np.where(self.P_bank == self.Pb)[0][0]]
        self.get_rabi_frequencies()
        
        δ02 = np.sum(self.f02(*self.nums))
        if self.F_states:
            δ02 = δ02 +(self.Ω010b**2 + self.Ω010r**2 + self.Ω011b**2 + self.Ω011r**2 + self.Ω011b**2 + self.Ω011r**2)/(4*self.ΔF)
        δ04 = np.sum(self.f04(*self.nums)) 
        δ06 = np.sum(self.f06(*self.nums))
        # δ08 = np.sum(self.f08(*self.nums))

        δ12 = np.sum(self.f12(*self.nums)) #
        if self.F_states:
            δ12 = δ12 + (self.Ω111b**2 + self.Ω111r**2 + self.Ω112b**2 + self.Ω112r**2 + self.Ω113b**2 + self.Ω113r**2)/(4*self.ΔF)
        δ14 = np.sum(self.f14(*self.nums))
        δ16 = np.sum(self.f16(*self.nums))
        # δ18 = np.sum(self.f18(*self.nums))

        δ22 = np.sum(self.f22(*self.nums)) #
        if self.F_states:
            δ22 = δ22 +(self.Ω212b**2 + self.Ω212r**2 + self.Ω213b**2 + self.Ω213r**2 + self.Ω214b**2 + self.Ω214r**2)/(4*self.ΔF)
        δ24 = np.sum(self.f24(*self.nums))
        δ26 = np.sum(self.f26(*self.nums))
        # δ28 = np.sum(self.f28(*self.nums))

        δ32 = np.sum(self.f32(*self.nums)) #
        if self.F_states:
            δ32 = δ32 +(self.Ω313b**2 + self.Ω313r**2 + self.Ω314b**2 + self.Ω314r**2 + self.Ω315b**2 + self.Ω315r**2)/(4*self.ΔF)
        δ34 = np.sum(self.f34(*self.nums))
        δ36 = np.sum(self.f36(*self.nums))
        # δ38 = np.sum(self.f38(*self.nums))

        δ42 = np.sum(self.f42(*self.nums)) #
        if self.F_states:
            δ42 = δ42 +(self.Ω414b**2 + self.Ω414r**2 + self.Ω415b**2 + self.Ω415r**2 + self.Ω416b**2 + self.Ω416r**2)/(4*self.ΔF)
        δ44 = np.sum(self.f44(*self.nums))
        δ46 = np.sum(self.f46(*self.nums))
        # δ48 = np.sum(self.f48(*self.nums))

        δ52 = np.sum(self.f52(*self.nums)) #
        if self.F_states:
            δ52 = δ52 +(self.Ω515b**2 + self.Ω515r**2 + self.Ω516b**2 + self.Ω516r**2 + self.Ω517b**2 + self.Ω517r**2)/(4*self.ΔF)
        δ54 = np.sum(self.f54(*self.nums))
        δ56 = np.sum(self.f56(*self.nums))
        # δ58 = np.sum(self.f58(*self.nums))

        # δ0 = δ02 + δ04 + δ06 + δ08
        # δ1 = δ12 + δ14 + δ16 + δ18 
        # δ2 = δ22 + δ24 + δ26 + δ28
        # δ3 = δ32 + δ34 + δ36 + δ38
        # δ4 = δ42 + δ44 + δ46 + δ48
        # δ5 = δ52 + δ54 + δ56 + δ58

        δ0 = δ02 #+ δ04
        δ1 = δ12 #+ δ14 
        δ2 = δ22 #+ δ24
        δ3 = δ32 #+ δ34
        δ4 = δ42 #+ δ44
        δ5 = δ52 #+ δ54 
        
        wr = 3*self.ω0/2 + δ0/2 - δ3/2    
        
        if self.transition == '+5/2<->-3/2':
                wr = 4*self.ω0/3 + δ0/3 - δ4/3
                
#         self.ω = wr        
        
        self.wr = np.append(self.wr, wr)
        
        # calculate state splittings for intermediate state detunings in analytics
        
        # zeroth order
        if self.ls_order == 0:
            w01 = self.ω0
            w12 = self.ω0
            w23 = self.ω0
            w34 = self.ω0
            w45 = self.ω0
        
        # second order
        if self.ls_order == 2:
            w01 = self.ω0 + δ02 - δ12
            w12 = self.ω0 + δ12 - δ22
            w23 = self.ω0 + δ22 - δ32
            w34 = self.ω0 + δ32 - δ42
            w45 = self.ω0 + δ42 - δ52

        # fourth order
        if self.ls_order == 4:

            w01 = self.ω0 + δ02 + δ04 - δ12 - δ14
            w12 = self.ω0 + δ12 + δ14 - δ22 - δ24
            w23 = self.ω0 + δ22 + δ24 - δ32 - δ34
            w34 = self.ω0 + δ32 + δ34 - δ42 - δ44
            w45 = self.ω0 + δ42 + δ44 - δ52 - δ54
        
        # sixth order
        if self.ls_order == 6:
            w01 = self.ω0 + δ02 + δ04 + δ06 - δ12 - δ14 - δ16
            w12 = self.ω0 + δ12 + δ14 + δ16 - δ22 - δ24 - δ26
            w23 = self.ω0 + δ22 + δ24 + δ26 - δ32 - δ34 - δ36
            w34 = self.ω0 + δ32 + δ34 + δ36 - δ42 - δ44 - δ46
            w45 = self.ω0 + δ42 + δ44 + δ46 - δ52 - δ54 - δ56
        
        # eighth order
        if self.ls_order == 8:
            w01 = self.ω0 + δ02 + δ04 + δ06 + δ08 - δ12 - δ14 - δ16 - δ18
            w12 = self.ω0 + δ12 + δ14 + δ16 + δ18 - δ22 - δ24 - δ26 - δ28
            w23 = self.ω0 + δ22 + δ24 + δ26 + δ28 - δ32 - δ34 - δ36 - δ38
            w34 = self.ω0 + δ32 + δ34 + δ36 + δ38 - δ42 - δ44 - δ46 - δ48
            w45 = self.ω0 + δ42 + δ44 + δ46 + δ48 - δ52 - δ54 - δ56 - δ58

        self.ω01 = w01
        self.ω12 = w12 + 1*self.ls_854
        self.ω23 = w23 + 2*self.ls_854
        self.ω34 = w34 + 3*self.ls_854
        self.ω45 = w45 + 4*self.ls_854

        self.δ02_bank = np.append(self.δ02_bank, δ02) 
        self.δ04_bank = np.append(self.δ04_bank, δ04)
        self.δ06_bank = np.append(self.δ06_bank, δ06)
        # self.δ08_bank = np.append(self.δ08_bank, δ08)

        self.δ12_bank = np.append(self.δ12_bank, δ12)
        self.δ14_bank = np.append(self.δ14_bank, δ14)
        self.δ16_bank = np.append(self.δ16_bank, δ16)
        # self.δ18_bank = np.append(self.δ18_bank, δ18)

        self.δ22_bank = np.append(self.δ22_bank, δ22)
        self.δ24_bank = np.append(self.δ24_bank, δ24)
        self.δ26_bank = np.append(self.δ26_bank, δ26)
        # self.δ28_bank = np.append(self.δ28_bank, δ28)

        self.δ32_bank = np.append(self.δ32_bank, δ32) 
        self.δ34_bank = np.append(self.δ34_bank, δ34)
        self.δ36_bank = np.append(self.δ36_bank, δ36)
        # self.δ38_bank = np.append(self.δ38_bank, δ38)

        self.δ42_bank = np.append(self.δ42_bank, δ42) 
        self.δ44_bank = np.append(self.δ44_bank, δ44)
        self.δ46_bank = np.append(self.δ46_bank, δ46)
        # self.δ48_bank = np.append(self.δ48_bank, δ48)

        self.δ52_bank = np.append(self.δ52_bank, δ52) 
        self.δ54_bank = np.append(self.δ54_bank, δ54)
        self.δ56_bank = np.append(self.δ56_bank, δ56)
        # self.δ58_bank = np.append(self.δ58_bank, δ58)
            
        return
    
    def analytics(self, Pb_bank, getf = True, sim_resonance = True):

        
        self.δ02_bank = np.array(())
        self.δ04_bank = np.array(())
        self.δ06_bank = np.array(())
        self.δ08_bank = np.array(())
        
        self.δ12_bank = np.array(())
        self.δ14_bank = np.array(())
        self.δ16_bank = np.array(())
        self.δ18_bank = np.array(())
        
        self.δ22_bank = np.array(())
        self.δ24_bank = np.array(())
        self.δ26_bank = np.array(())
        self.δ28_bank = np.array(())
        
        self.δ32_bank = np.array(())
        self.δ34_bank = np.array(())
        self.δ36_bank = np.array(())
        self.δ38_bank = np.array(())
        
        self.δ42_bank = np.array(())
        self.δ44_bank = np.array(())
        self.δ46_bank = np.array(())
        self.δ48_bank = np.array(())
        
        self.δ52_bank = np.array(())
        self.δ54_bank = np.array(())
        self.δ56_bank = np.array(())
        self.δ58_bank = np.array(())
        
        self.Ω4 = np.array(())
        self.Ω6 = np.array(())
        
        self.Ω4b = np.array(())
        self.Ω6b = np.array(())
        
        self.Ω46 = np.array(())
        self.Ω48 = np.array(())
        
        self.Ω46_2 = np.array(())
        self.Ω48_2 = np.array(())
        
        self.Ω4c = np.array(())
        self.Ω6c = np.array(())
        
        self.Ω4f = np.array(())
        self.Ω6f = np.array(())
        
        self.Ω4fc = np.array(())
        self.Ω6fc = np.array(())
        
        self.wr = np.array(())
        
        self.Ω06r_bank = np.array(())
        self.Ω06b_bank = np.array(())
        
        self.Ω16r_bank = np.array(())
        self.Ω16b_bank = np.array(())
        self.Ω17r_bank = np.array(())
        self.Ω17b_bank = np.array(())
        
        self.Ω26r_bank = np.array(())
        self.Ω26b_bank = np.array(())
        self.Ω27r_bank = np.array(())
        self.Ω27b_bank = np.array(())
        self.Ω28r_bank = np.array(())
        self.Ω28b_bank = np.array(())
        
        self.Ω37r_bank = np.array(())
        self.Ω37b_bank = np.array(())
        self.Ω38r_bank = np.array(())
        self.Ω38b_bank = np.array(())
        self.Ω39r_bank = np.array(())
        self.Ω39b_bank = np.array(())
        
        self.Ω48r_bank = np.array(())
        self.Ω48b_bank = np.array(())
        self.Ω49r_bank = np.array(())
        self.Ω49b_bank = np.array(())
        
        self.Ω59r_bank = np.array(())
        self.Ω59b_bank = np.array(())
        
        self.Ω06rc_bank = np.array(())
        self.Ω06bc_bank = np.array(())
        
        self.Ω16rc_bank = np.array(())
        self.Ω16bc_bank = np.array(())
        self.Ω17rc_bank = np.array(())
        self.Ω17bc_bank = np.array(())
        
        self.Ω26rc_bank = np.array(())
        self.Ω26bc_bank = np.array(())
        self.Ω27rc_bank = np.array(())
        self.Ω27bc_bank = np.array(())
        self.Ω28rc_bank = np.array(())
        self.Ω28bc_bank = np.array(())
        
        self.Ω37rc_bank = np.array(())
        self.Ω37bc_bank = np.array(())
        self.Ω38rc_bank = np.array(())
        self.Ω38bc_bank = np.array(())
        self.Ω39rc_bank = np.array(())
        self.Ω39bc_bank = np.array(())
        
        self.Ω48rc_bank = np.array(())
        self.Ω48bc_bank = np.array(())
        self.Ω49rc_bank = np.array(())
        self.Ω49bc_bank = np.array(())
        
        self.Ω59rc_bank = np.array(())
        self.Ω59bc_bank = np.array(())

        self.Ω010r_bank = np.array(())
        self.Ω010b_bank = np.array(())        
        self.Ω011r_bank = np.array(())
        self.Ω011b_bank = np.array(())
        self.Ω012r_bank = np.array(())
        self.Ω012b_bank = np.array(())

        self.Ω111r_bank = np.array(())
        self.Ω111b_bank = np.array(())        
        self.Ω112r_bank = np.array(())
        self.Ω112b_bank = np.array(())
        self.Ω113r_bank = np.array(())
        self.Ω113b_bank = np.array(())
        
        self.Ω212r_bank = np.array(())
        self.Ω212b_bank = np.array(())        
        self.Ω213r_bank = np.array(())
        self.Ω213b_bank = np.array(())
        self.Ω214r_bank = np.array(())
        self.Ω214b_bank = np.array(())
        
        self.Ω313r_bank = np.array(())
        self.Ω313b_bank = np.array(())        
        self.Ω314r_bank = np.array(())
        self.Ω314b_bank = np.array(())
        self.Ω315r_bank = np.array(())
        self.Ω315b_bank = np.array(())        
        
        self.Ω414r_bank = np.array(())
        self.Ω414b_bank = np.array(())        
        self.Ω415r_bank = np.array(())
        self.Ω415b_bank = np.array(())
        self.Ω416r_bank = np.array(())
        self.Ω416b_bank = np.array(())      
        
        self.Ω515r_bank = np.array(())
        self.Ω515b_bank = np.array(())        
        self.Ω516r_bank = np.array(())
        self.Ω516b_bank = np.array(())
        self.Ω517r_bank = np.array(())
        self.Ω517b_bank = np.array(())           
        
        self.wr_bank = np.array(())
        self.w01_bank = np.array(())
        self.w12_bank = np.array(())
        self.w23_bank = np.array(())
        self.w34_bank = np.array(())
        self.w45_bank = np.array(())    
    
        self.P_bank = Pb_bank
        for Pb in Pb_bank:
            
            self.Pb = Pb
            # if sim_resonance:
            #     ind = np.where(Pb_bank == Pb)[0][0]
            #     self.ω = self.w_fit_bank[ind]
                
            self.get_rabi_frequencies()
            self.calc_lightshifts(getf = getf)
            
            if not self.pred:
                self.ω = self.w_num_bank[np.where(Pb_bank == self.Pb)[0][0]]
                
                self.calc_lightshifts(getf = getf)
                
            self.get_rabi_frequencies()
            
            # print(self.Ω06r)
                        
            self.Ω4b_terms = self.f03_4(*self.nums)
            Ω4b = np.abs(np.sum(self.Ω4b_terms)) 
            self.Ω4c_terms = self.f03_4c(*self.nums)
            Ω4c = np.abs(np.sum(self.Ω4c_terms))  
            self.Ω4f_terms = self.f03_4f(*self.nums)
            Ω4f = np.abs(np.sum(self.Ω4f_terms))  
            self.Ω4fc_terms = self.f03_4fc(*self.nums)
            Ω4fc = np.abs(np.sum(self.Ω4fc_terms))  
            
            self.Ω46b_terms = self.f03_6(*self.nums)
            Ω46b = np.sum(self.Ω46b_terms)
            self.Ω46fc_terms = self.f03_6fc(*self.nums)
            Ω46fc = np.sum(self.Ω46fc_terms)
            
            self.Ω48b_terms = self.f03_8(*self.nums)
            Ω48b = np.sum(self.Ω48b_terms)
            
            self.Ω46_2b_terms = self.f03_6_2(*self.nums)
            Ω46_2b = np.abs(np.sum(self.Ω46_2b_terms)) 
            self.Ω48_2b_terms = self.f03_8_2(*self.nums)
            Ω48_2b = np.abs(np.sum(self.Ω48_2b_terms)) 
            
            
            self.Ω6b_terms = self.f04_6(*self.nums)
            Ω6b = np.abs(np.sum(self.Ω6b_terms)) 
            self.Ω6c_terms = self.f04_6c(*self.nums)
            Ω6c = np.abs(np.sum(self.Ω6c_terms))  
            self.Ω6f_terms = self.f04_6f(*self.nums)
            Ω6f = np.abs(np.sum(self.Ω6f_terms))  
            self.Ω6fc_terms = self.f04_6fc(*self.nums)
            Ω6fc = np.abs(np.sum(self.Ω6fc_terms)) 
              
            if not self.F_states and not self.counter_rot:
                Ω4 = np.abs(Ω4b)
                Ω6 = np.abs(Ω6b)
                Ω46 = Ω46b
                Ω48 = Ω48b
                Ω46_2 = np.abs(Ω46_2b)
                Ω48_2 = np.abs(Ω48_2b)
                
                self.Ω4_terms = self.Ω4b_terms
                self.Ω6_terms = self.Ω6b_terms
                self.Ω46_terms = self.Ω46b_terms
                self.Ω48_terms = self.Ω48b_terms
                self.Ω46_2_terms = self.Ω46_2b_terms
                self.Ω48_2_terms = self.Ω48_2b_terms
                
            if not self.F_states and self.counter_rot:
                Ω4 = np.abs(Ω4c)
                Ω6 = np.abs(Ω6c)
                self.Ω4_terms = self.Ω4c_terms
                self.Ω6_terms = self.Ω6c_terms
                
            if self.F_states and not self.counter_rot:
                Ω4 = np.abs(Ω4f)
                Ω6 = np.abs(Ω6f)
                self.Ω4_terms = self.Ω4f_terms
                self.Ω6_terms = self.Ω6f_terms       
                
            if self.F_states and self.counter_rot:
                Ω4 = np.abs(Ω4fc)
                Ω46 = np.abs(Ω46fc)
                Ω6 = np.abs(Ω6fc)
                self.Ω4_terms = self.Ω4fc_terms
                self.Ω6_terms = self.Ω6fc_terms      
                
            if self.ls_854 != 0:
                self.ω = self.ω01  
                wr = self.ω01      
                Ω4 = self.Ω06r*self.Ω16b/(2*self.Δ)
                
            self.Ω06r_bank = np.append(self.Ω06r_bank, self.Ω06r)
            self.Ω06b_bank = np.append(self.Ω06b_bank, self.Ω06b)

            self.Ω16r_bank = np.append(self.Ω16r_bank, self.Ω16r)
            self.Ω16b_bank = np.append(self.Ω16b_bank, self.Ω16b)
            self.Ω17r_bank = np.append(self.Ω17r_bank, self.Ω17r)
            self.Ω17b_bank = np.append(self.Ω17b_bank, self.Ω17b)

            self.Ω26r_bank = np.append(self.Ω26r_bank, self.Ω26r)
            self.Ω26b_bank = np.append(self.Ω26b_bank, self.Ω26b)
            self.Ω27r_bank = np.append(self.Ω27r_bank, self.Ω27r)
            self.Ω27b_bank = np.append(self.Ω27b_bank, self.Ω27b)
            self.Ω28r_bank = np.append(self.Ω28r_bank, self.Ω28r)
            self.Ω28b_bank = np.append(self.Ω28b_bank, self.Ω28b)

            self.Ω37r_bank = np.append(self.Ω37r_bank, self.Ω37r)
            self.Ω37b_bank = np.append(self.Ω37b_bank, self.Ω37b)
            self.Ω38r_bank = np.append(self.Ω38r_bank, self.Ω38r)
            self.Ω38b_bank = np.append(self.Ω38b_bank, self.Ω38b)
            self.Ω39r_bank = np.append(self.Ω39r_bank, self.Ω39r)
            self.Ω39b_bank = np.append(self.Ω39b_bank, self.Ω39b)

            self.Ω48r_bank = np.append(self.Ω48r_bank, self.Ω48r)
            self.Ω48b_bank = np.append(self.Ω48b_bank, self.Ω48b)
            self.Ω49r_bank = np.append(self.Ω49r_bank, self.Ω49r)
            self.Ω49b_bank = np.append(self.Ω49b_bank, self.Ω49b)

            self.Ω59r_bank = np.append(self.Ω59r_bank, self.Ω59r)
            self.Ω59b_bank = np.append(self.Ω59b_bank, self.Ω59b)
            
            self.Ω06rc_bank = np.append(self.Ω06rc_bank, self.Ω06rc)
            self.Ω06bc_bank = np.append(self.Ω06bc_bank, self.Ω06bc)

            self.Ω16rc_bank = np.append(self.Ω16rc_bank, self.Ω16rc)
            self.Ω16bc_bank = np.append(self.Ω16bc_bank, self.Ω16bc)
            self.Ω17rc_bank = np.append(self.Ω17rc_bank, self.Ω17rc)
            self.Ω17bc_bank = np.append(self.Ω17bc_bank, self.Ω17bc)

            self.Ω26rc_bank = np.append(self.Ω26rc_bank, self.Ω26rc)
            self.Ω26bc_bank = np.append(self.Ω26bc_bank, self.Ω26bc)
            self.Ω27rc_bank = np.append(self.Ω27rc_bank, self.Ω27rc)
            self.Ω27bc_bank = np.append(self.Ω27bc_bank, self.Ω27bc)
            self.Ω28rc_bank = np.append(self.Ω28rc_bank, self.Ω28rc)
            self.Ω28bc_bank = np.append(self.Ω28bc_bank, self.Ω28bc)

            self.Ω37rc_bank = np.append(self.Ω37rc_bank, self.Ω37rc)
            self.Ω37bc_bank = np.append(self.Ω37bc_bank, self.Ω37bc)
            self.Ω38rc_bank = np.append(self.Ω38rc_bank, self.Ω38rc)
            self.Ω38bc_bank = np.append(self.Ω38bc_bank, self.Ω38bc)
            self.Ω39rc_bank = np.append(self.Ω39rc_bank, self.Ω39rc)
            self.Ω39bc_bank = np.append(self.Ω39bc_bank, self.Ω39bc)

            self.Ω48rc_bank = np.append(self.Ω48rc_bank, self.Ω48rc)
            self.Ω48bc_bank = np.append(self.Ω48bc_bank, self.Ω48bc)
            self.Ω49rc_bank = np.append(self.Ω49rc_bank, self.Ω49rc)
            self.Ω49bc_bank = np.append(self.Ω49bc_bank, self.Ω49bc)

            self.Ω59rc_bank = np.append(self.Ω59rc_bank, self.Ω59rc)
            self.Ω59bc_bank = np.append(self.Ω59bc_bank, self.Ω59bc)
            
            self.Ω010r_bank = np.append(self.Ω010r_bank, self.Ω010r)
            self.Ω010b_bank = np.append(self.Ω010b_bank, self.Ω010b)        
            self.Ω011r_bank = np.append(self.Ω011r_bank, self.Ω011r)
            self.Ω011b_bank = np.append(self.Ω011b_bank, self.Ω011b)
            self.Ω012r_bank = np.append(self.Ω012r_bank, self.Ω012r)
            self.Ω012b_bank = np.append(self.Ω012b_bank, self.Ω012b)

            self.Ω111r_bank = np.append(self.Ω111r_bank, self.Ω111r)
            self.Ω111b_bank = np.append(self.Ω111b_bank, self.Ω111b)        
            self.Ω112r_bank = np.append(self.Ω112r_bank, self.Ω112r)
            self.Ω112b_bank = np.append(self.Ω112b_bank, self.Ω112b)
            self.Ω112r_bank = np.append(self.Ω112r_bank, self.Ω112r)
            self.Ω113b_bank = np.append(self.Ω113b_bank, self.Ω113b)

            self.Ω212r_bank = np.append(self.Ω212r_bank, self.Ω212r)
            self.Ω212b_bank = np.append(self.Ω212b_bank, self.Ω212b)        
            self.Ω213r_bank = np.append(self.Ω213r_bank, self.Ω213r)
            self.Ω213b_bank = np.append(self.Ω213b_bank, self.Ω213b)
            self.Ω214r_bank = np.append(self.Ω214r_bank, self.Ω214r)
            self.Ω214b_bank = np.append(self.Ω214b_bank, self.Ω214b)

            self.Ω313r_bank = np.append(self.Ω313r_bank, self.Ω313r)
            self.Ω313b_bank = np.append(self.Ω313b_bank, self.Ω313b)        
            self.Ω314r_bank = np.append(self.Ω314r_bank, self.Ω314r)
            self.Ω314b_bank = np.append(self.Ω314b_bank, self.Ω314b)
            self.Ω315r_bank = np.append(self.Ω315r_bank, self.Ω315r)
            self.Ω315b_bank = np.append(self.Ω315b_bank, self.Ω315b)        

            self.Ω414r_bank = np.append(self.Ω414r_bank, self.Ω414r)
            self.Ω414b_bank = np.append(self.Ω414b_bank, self.Ω414b)        
            self.Ω415r_bank = np.append(self.Ω415r_bank, self.Ω415r)
            self.Ω415b_bank = np.append(self.Ω415b_bank, self.Ω415b)
            self.Ω416r_bank = np.append(self.Ω416r_bank, self.Ω416r)
            self.Ω416b_bank = np.append(self.Ω416b_bank, self.Ω416b)      

            self.Ω515r_bank = np.append(self.Ω515r_bank, self.Ω515r)
            self.Ω515b_bank = np.append(self.Ω515b_bank, self.Ω515b)        
            self.Ω516r_bank = np.append(self.Ω516r_bank, self.Ω516r)
            self.Ω516b_bank = np.append(self.Ω516b_bank, self.Ω516b)
            self.Ω517r_bank = np.append(self.Ω517r_bank, self.Ω517r)
            self.Ω517b_bank = np.append(self.Ω517b_bank, self.Ω517b)     
            
            self.wr_bank = np.append(self.wr_bank, self.ω)
            self.w01_bank = np.append(self.w01_bank, self.ω01)
            self.w12_bank = np.append(self.w12_bank, self.ω12)
            self.w23_bank = np.append(self.w23_bank, self.ω23)
            self.w34_bank = np.append(self.w34_bank, self.ω34)
            self.w45_bank = np.append(self.w45_bank, self.ω45)            
            
            
            self.Ω4 = np.append(self.Ω4, Ω4)
            self.Ω6 = np.append(self.Ω6, Ω6)

            self.Ω46 = np.append(self.Ω46, Ω46)
#             self.Ω48 = np.append(self.Ω48, Ω48)
            
#             self.Ω46_2 = np.append(self.Ω46_2, Ω46_2)
#             self.Ω48_2 = np.append(self.Ω48_2, Ω48_2)

#             self.Ω4b = np.append(self.Ω4b, Ω4b)
#             self.Ω6b = np.append(self.Ω6b, Ω6b)
            
#             self.Ω4c = np.append(self.Ω4c, Ω4c)
#             self.Ω6c = np.append(self.Ω6c, Ω6c)
            
#             self.Ω4f = np.append(self.Ω4f, Ω4f)
#             self.Ω6f = np.append(self.Ω6f, Ω6f)
            
#             self.Ω4fc = np.append(self.Ω4fc, Ω4fc)
#             self.Ω6fc = np.append(self.Ω6fc, Ω6fc)
            
        return            
            
    def arr_to_val(self, arr):
        val = 0
        for i in range(len(arr)):
            val = val + eval(str(arr[i]), {}, self.eval_dict)
        return val
        
    def get_f(self):
        
        path = "\\Users\\Gregory\\multi_photon_simulations\\n_photon\\Sept_25_edits\\convergence\\rabi_frequencies\\"
        
        self.f03_4 = sp.lambdify(self.symbols,np.load(path + "03_4.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_4c = sp.lambdify(self.symbols,np.load(path + "03_4c_imp.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_4f = sp.lambdify(self.symbols,np.load(path + "03_4f_imp.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_4fc = sp.lambdify(self.symbols,np.load(path + "03_4_cf.npy", allow_pickle=True).tolist(),modules='numpy')
        
        self.f03_6 = sp.lambdify(self.symbols,np.load(path + "03_6.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_6fc = sp.lambdify(self.symbols,np.load(path + "03_6_cf.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_8 = sp.lambdify(self.symbols,np.load(path + "03_8.npy", allow_pickle=True).tolist(),modules='numpy')
        
        self.f03_6_2 = sp.lambdify(self.symbols,np.load(path + "03_6_2.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f03_8_2 = sp.lambdify(self.symbols,np.load(path + "03_8_2.npy", allow_pickle=True).tolist(),modules='numpy')

        self.f04_6 = sp.lambdify(self.symbols,np.load(path + "04_6.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f04_6c = sp.lambdify(self.symbols,np.load(path + "04_6c.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f04_6f = sp.lambdify(self.symbols,np.load(path + "04_6f.npy", allow_pickle=True).tolist(),modules='numpy')
        self.f04_6fc = sp.lambdify(self.symbols,np.load(path + "04_6fc.npy", allow_pickle=True).tolist(),modules='numpy')
        
        path = "\\Users\\Gregory\\multi_photon_simulations\\n_photon\\Sept_25_edits\\higher_order_stark_shifts_2\\"

        with tqdm(total= 24, desc="read in analytics") as pbar_an:
      
            if not self.counter_rot:
                print('a')
                self.f02 = sp.lambdify(self.symbols,np.load(path + "02.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f04 = sp.lambdify(self.symbols,np.load(path + "04.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f06 = sp.lambdify(self.symbols,np.load(path + "06.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f08 = sp.lambdify(self.symbols,np.load(path + "08.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f12 = sp.lambdify(self.symbols,np.load(path + "12.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f14 = sp.lambdify(self.symbols,np.load(path + "14.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f16 = sp.lambdify(self.symbols,np.load(path + "16.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f18 = sp.lambdify(self.symbols,np.load(path + "18.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f22 = sp.lambdify(self.symbols,np.load(path + "22.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f24 = sp.lambdify(self.symbols,np.load(path + "24.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f26 = sp.lambdify(self.symbols,np.load(path + "26.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f28 = sp.lambdify(self.symbols,np.load(path + "28.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f32 = sp.lambdify(self.symbols,np.load(path + "32.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f34 = sp.lambdify(self.symbols,np.load(path + "34.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f36 = sp.lambdify(self.symbols,np.load(path + "36.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f38 = sp.lambdify(self.symbols,np.load(path + "38.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f42 = sp.lambdify(self.symbols,np.load(path + "42.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f44 = sp.lambdify(self.symbols,np.load(path + "44.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f46 = sp.lambdify(self.symbols,np.load(path + "46.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f48 = sp.lambdify(self.symbols,np.load(path + "48.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f52 = sp.lambdify(self.symbols,np.load(path + "52.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f54 = sp.lambdify(self.symbols,np.load(path + "54.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f56 = sp.lambdify(self.symbols,np.load(path + "56.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                # self.f58 = sp.lambdify(self.symbols,np.load(path + "58.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                
            if self.counter_rot:
                print('h')
                self.f02 = sp.lambdify(self.symbols,np.load(path + "02_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f04 = sp.lambdify(self.symbols,np.load(path + "04_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f06 = sp.lambdify(self.symbols,np.load(path + "06.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f08 = sp.lambdify(self.symbols,np.load(path + "08.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f12 = sp.lambdify(self.symbols,np.load(path + "12_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f14 = sp.lambdify(self.symbols,np.load(path + "14_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f16 = sp.lambdify(self.symbols,np.load(path + "16.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f18 = sp.lambdify(self.symbols,np.load(path + "18.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f22 = sp.lambdify(self.symbols,np.load(path + "22_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f24 = sp.lambdify(self.symbols,np.load(path + "24_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f26 = sp.lambdify(self.symbols,np.load(path + "26.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f28 = sp.lambdify(self.symbols,np.load(path + "28.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f32 = sp.lambdify(self.symbols,np.load(path + "32_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f34 = sp.lambdify(self.symbols,np.load(path + "34_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f36 = sp.lambdify(self.symbols,np.load(path + "36.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f38 = sp.lambdify(self.symbols,np.load(path + "38.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f42 = sp.lambdify(self.symbols,np.load(path + "42_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f44 = sp.lambdify(self.symbols,np.load(path + "44_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f46 = sp.lambdify(self.symbols,np.load(path + "46.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f48 = sp.lambdify(self.symbols,np.load(path + "48.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f52 = sp.lambdify(self.symbols,np.load(path + "52_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f54 = sp.lambdify(self.symbols,np.load(path + "54_counter.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f56 = sp.lambdify(self.symbols,np.load(path + "56.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                self.f58 = sp.lambdify(self.symbols,np.load(path + "58.npy", allow_pickle=True).tolist(),modules='numpy')
                pbar_an.update(1)
                
        return
            
            
    def get_populations(self):
        
        self.p52 = np.array(())
        self.p32 = np.array(())
        self.p12 = np.array(())
        self.m12 = np.array(())
        self.m32 = np.array(())
        self.m52 = np.array(())
        
        for ψ in self.ψ:
            self.p52 = np.append(self.p52, np.abs(ψ[0][0][0])**2)
            self.p32 = np.append(self.p32, np.abs(ψ[1][0][0])**2)
            self.p12 = np.append(self.p12, np.abs(ψ[2][0][0])**2)
            self.m12 = np.append(self.m12, np.abs(ψ[3][0][0])**2)
            self.m32 = np.append(self.m32, np.abs(ψ[4][0][0])**2)
            self.m52 = np.append(self.m52, np.abs(ψ[5][0][0])**2)
        return            