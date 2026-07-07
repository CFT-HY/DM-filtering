import numpy as np
import pickle
import argparse
from pttools.models import BagModel
from filtering_diffTemp import find_T_vp_from_bubble, dm_abundance
from filtering_diffTemp import dm_abundance


def Tout_dependence(m_chi_in, v_wall, Temp_scale, alpha_n):
    model = BagModel(a_s=11.65, a_b=11.582548)
    g = 2
    y = 2
    Tin, Tout_pttools, T0, T_crit, v_p, Td, Td_in = find_T_vp_from_bubble(model, v_wall, alpha_n, Temp_scale)
    print(Tin, Tout_pttools, T0, T_crit, Td, v_p)
    zmax = 0.5 / T0
    pmax = 80 * T0
    m_phi = T0
    N = 20
    Tout_list = np.linspace(Tin, T_crit, N)
    DM = np.empty((N))
    for i, Tout in enumerate(Tout_list):
        DM[i], channels = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    info = (T0, Tin, Tout_pttools, T_crit, m_chi_in, alpha_n, v_wall, g, y)
    data = (info, DM, Tout_list)
    if channels is None:
        channels_txt = "_nochannels"
    else:
        channels_txt = "_channels{}".format(channels)
    with open('./DM_alpha{}_v{}_m{}_T0{}{}_Tout_test.pickle'.format(alpha_n, v_wall, int(m_chi_in/T0), T0, channels_txt), 'wb') as f:
        pickle.dump(data, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vwall", type=float,
                        help="wall velocity")
    parser.add_argument("-a", "--alpha_n", type=float,
                        help="strength of the transition")
    parser.add_argument("-T", "--temperature", type=float,
                        help="Nucleation temperature")
    parser.add_argument("-m", "--m_chi", type=float,
                        help="mass of chi divided by temperature")
 
    args = parser.parse_args()
    v_wall = args.vwall
    alpha_n = args.alpha_n
    Temp_scale = args.temperature
    m_chi_in = args.m_chi*Temp_scale
    Tout_dependence(m_chi_in, v_wall, Temp_scale, alpha_n)


if __name__ == "__main__":
    main()
