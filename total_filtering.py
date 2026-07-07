import numpy as np
from pttools.bubble import Bubble, Phase
from filtering_diffTemp import dm_abundance, find_T_vp_from_bubble
from pttools.models import BagModel


def DM_bubble_droplet_comparison(model, m_chi_in, Temp_scale, v_wall, alpha_n, g, y, T_crit_frac=None, frac_d_heated=0, frac_b=0.5):

    Tin, Tout, T0, T_crit, v_p, Tout_d, Tin_d = find_T_vp_from_bubble(model, v_wall, alpha_n, Temp_scale)
    print(Tin, Tout, T0, T_crit, Tout_d, v_p)
    zmax = 0.5 / T0
    pmax = 80 * T0
    m_phi = T0

    if T_crit_frac is None:
        Tout_d = Tout_d
    else:
        Tout_d = T_crit*T_crit_frac
    print("Tout droplet", Tout_d)
    DM_bub, channels = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    if frac_d_heated == 0 or T_crit_frac is None:
        DM_drop, channels = dm_abundance(Tin_d, Tout_d, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
        DM_drop_heated = 0
    else:
        DM_drop, channels = dm_abundance(Tin_d, Tout_d, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
        DM_drop_heated, channels = dm_abundance(Tin_d, Tout_d, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    print("Tin", Tin, "Tout", Tout, "Tnuc", T0, "Tcrit", T_crit, "Tout_d (pttools)", Tout_d)
    print("Tind", Tin_d)
    print("v plasma", v_p)
    print("dm from bubbles", DM_bub)
    print("dm from droplets", DM_drop)
    print("dm heated droplets", DM_drop_heated, "Theat", Tout_d)
    DM_total = frac_b * DM_bub + (1-frac_b-frac_d_heated) * DM_drop + frac_d_heated * DM_drop_heated
    print("dm total", DM_total)
    print("dmD/dmB", DM_drop/DM_bub)
    return DM_total, DM_bub, DM_drop, DM_drop_heated, channels
