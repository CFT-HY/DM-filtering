import numpy as np
import pickle
import argparse
from pttools.models import BagModel
from filtering_diffA_boosted import find_T_vp_from_bubble, dm_abundance


def Tout_dependence(model, m_chi_in, v_wall, Temp_scale, alpha_n):
    """
    Calculates the DM abundance from the bubble expansion stage as a
    function of the temperature outside the bubble, Tout, with everything
    else fixed to the PTtools values. Tout takes values from Tin to
    T_crit. No collisions, g = 2, y = 2 and m_phi = Tn.

    The result is saved as (info, DM, Tout_list) with 
    info = (Tn, Tin, Tout_pttools, T_crit, m_chi_in, alpha_n, v_wall, g, y, v_p).

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    v_wall : np.float
        Wall velocity of the expanding bubble.
    Temp_scale : np.float
        Nucleation temperature in GeV.
    alpha_n : np.float
        Transition strength at nucleation.
    """
    g = 2
    y = 2
    Tin, Tout_pttools, Tn, T_crit, v_p, Td, Td_in, T_end = find_T_vp_from_bubble(model, v_wall, alpha_n, Temp_scale)
    print(Tin, Tout_pttools, Tn, T_crit, Td, v_p)
    zmax = 0.5 / Tn
    pmax = 80 * Tn
    m_phi = Tn
    N = 20
    Tout_list = np.linspace(Tin, T_crit, N)
    DM = np.empty((N))
    for i, Tout in enumerate(Tout_list):
        DM[i], channels, nchi = dm_abundance(Tin, Tout, Tn, T_end, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    info = (Tn, Tin, Tout_pttools, T_crit, m_chi_in, alpha_n, v_wall, g, y, v_p)
    data = (info, DM, Tout_list)
    if channels is None:
        channels_txt = "_nochannels"
    else:
        channels_txt = "_channels{}".format(channels)
    with open('./DM_alpha{}_v{}_m{}_Tn{}{}_Tout_test.pickle'.format(alpha_n, v_wall, int(m_chi_in/Tn), Tn, channels_txt), 'wb') as f:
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

    a_s = 11.65
    a_b = 11.582548
    model = BagModel(a_s=a_s, a_b=a_b)

    args = parser.parse_args()
    v_wall = args.vwall
    alpha_n = args.alpha_n
    Temp_scale = args.temperature
    m_chi_in = args.m_chi*Temp_scale
    Tout_dependence(model, m_chi_in, v_wall, Temp_scale, alpha_n)


if __name__ == "__main__":
    main()
