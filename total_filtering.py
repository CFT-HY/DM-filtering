import numpy as np
from pttools.bubble import Bubble, Phase
from filtering_diffA_boosted import dm_abundance, find_T_vp_from_bubble
from pttools.models import BagModel


def DM_bubble_droplet_comparison(model, m_chi_in, Temp_scale, v_wall, alpha_n, g, y, T_crit_frac=None, channels=None, frac_b=0.5):
    """
    Calculates the DM abundance from the bubble expansion stage and the
    droplet stage, and combines them as
    DM_total = frac_b * DM_bub + (1 - frac_b) * DM_drop.

    The temperatures and plasma velocity are found with PTtools.
    Uses m_phi = Tn.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Temp_scale : np.float
        Nucleation temperature in GeV.
    v_wall : np.float
        Wall velocity of the expanding bubble.
    alpha_n : np.float
        Transition strength at nucleation.
    g : np.float
        Degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    T_crit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        T_crit_frac * T_crit instead of the PTtools value.
    channels : str or None
        Collision channels passed to dm_abundance, e.g. "14".
        None switches collisions off.
    frac_b : np.float
        Weight of the bubble expansion stage in DM_total.

    Returns
    -------
    DM_total : np.float
        Combined Omega h^2.
    DM_bub : np.float
        Omega h^2 from the bubble expansion stage.
    DM_drop : np.float
        Omega h^2 from the droplet stage.
    channels : str or None
        The channels used.
    """

    Tin, Tout, Tn, T_crit, v_p, Tout_d, Tin_d, Tend = find_T_vp_from_bubble(model, v_wall, alpha_n, Temp_scale)
    print(Tin, Tout, Tn, T_crit, Tout_d, v_p)
    zmax = 0.5 / Tn
    pmax = 80 * Tn
    m_phi = Tn

    if T_crit_frac is not None:
        print("fraction increase", T_crit*T_crit_frac/Tout_d)
        Tout_d = T_crit*T_crit_frac

    print("Tcrit_frac", T_crit_frac)

    # DM from bubbles
    DM_bub, channels, nchi = dm_abundance(Tin, Tout, Tn, Tend, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels)
    # DM from droplets
    DM_drop, channels, nchi = dm_abundance(Tin_d, Tout_d, Tn, Tend, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels)

    print("Tin", Tin, "Tout", Tout, "Tnuc", Tn, "Tcrit", T_crit, "Tin_d", Tin_d, "Tout_d", Tout_d)
    print("v plasma", v_p)
    print("dm from bubbles", DM_bub)
    print("dm from droplets", DM_drop)
    DM_total = frac_b * DM_bub + (1-frac_b) * DM_drop
    print("dm total", DM_total)
    print("dmD/dmB", DM_drop/DM_bub)
    return DM_total, DM_bub, DM_drop, channels
