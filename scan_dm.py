import numpy as np
from pttools.bubble import Bubble, Phase
from pttools.models import BagModel
import pickle
from filtering_diffTemp import alpha_min, alpha_max, find_T_vp_from_bubble
from total_filtering import DM_bubble_droplet_comparison
from calculate_dm_range import dm_T_m_for_v_bd
import argparse


def find_mchi_range(model, Temp_scale, v_wall, alpha_n, g, y, Tcrit_frac, frac_d_heated=0, method=DM_bubble_droplet_comparison):

    mchi_range_begin = 25
    mchi_range_end = 65
    if Tcrit_frac is not None:
        mchi_range_begin = 80
        mchi_range_end = 125

    while True:
        print("\nmchi range begin", mchi_range_begin)
        DM_total = method(model, mchi_range_begin*Temp_scale[0], Temp_scale[0], v_wall, alpha_n, g, y, Tcrit_frac, frac_d_heated)[0]
        if DM_total >= 0.12 and DM_total <= 0.3:
            break
        elif DM_total > 100:
            mchi_range_begin = mchi_range_begin + 5 * int(np.log10(DM_total*10)/3)
        elif DM_total > 0.3:
            mchi_range_begin += 4
        elif DM_total < 10**-5:
            mchi_range_begin = mchi_range_begin + 5 * np.around(np.log10(DM_total)/2)
        else:
            mchi_range_begin -= 1

    while True:
        print("\nmchi range end", mchi_range_end)
        DM_total = method(model, mchi_range_end*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_n, g, y, Tcrit_frac, frac_d_heated)[0]
        if DM_total <= 0.12 and DM_total >= 0.05:
            break
        elif DM_total < 10**-5:
            mchi_range_end = mchi_range_end + 5 * np.around(np.log10(DM_total)/2)
        elif DM_total < 0.05:
            mchi_range_end -= 4
        elif DM_total > 100:
            mchi_range_end = mchi_range_end + 5 * int(np.log10(DM_total*10)/3)
        else:
            mchi_range_end += 1

    return mchi_range_begin, mchi_range_end


def scan_over_T_m(v_wall, Temp_scale, g, y, Tcrit_frac, model, frac_d_heated=0):

    print("v_wall", v_wall)

    alpha_n_min = 0.002  # alpha_min(v_wall, model)
    alpha_n_max = alpha_max(v_wall, model)

    alpha_ns = [alpha_n_min, alpha_n_max]
    print(alpha_n_min, alpha_n_max, "\n")

    if Tcrit_frac is not None:
        Tcrit_s = "_Toutd={}".format(Tcrit_frac)
    else:
        Tcrit_s = ""
    if frac_d_heated != 0:
        heated_s = "_{}heated".format(frac_d_heated)
    else:
        heated_s = ""

    for alpha_n in alpha_ns:
        mchi_range_begin, mchi_range_end = find_mchi_range(model, Temp_scale, v_wall, alpha_n, g, y, Tcrit_frac, frac_d_heated)

        m_chi_range_div_Temp = (np.arange(mchi_range_begin, mchi_range_end+1))

        DM_total, DM_bub, DM_drop, DM_heated, channels = dm_T_m_for_v_bd(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac, frac_d_heated)
        DMdrop_frac = DM_drop / DM_bub
        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        if frac_d_heated != 0:
            DMdrop_frac = DM_heated / DM_drop
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        data = (info, DM_total, DMdrop_frac, DM_bub, DM_drop, DM_heated)
        with open('./DM_scan_alpha{}_v{}{}{}{}.pickle'.format(alpha_n, v_wall, heated_s, Tcrit_s, channels_txt), 'wb') as f:
            pickle.dump(data, f)

    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vwall", type=float,
                        help="wall velocity")

    args = parser.parse_args()
    v_wall = args.vwall
    Temp_scale = np.logspace(1, 6, num=6)
    model = BagModel(a_s=11.65, a_b=11.582548)
    print(v_wall)

    g = 2
    y = 2

    Tcrit_frac = None

    frac_d_heated = 0

    scan_over_T_m(v_wall, Temp_scale, g, y, Tcrit_frac, model, frac_d_heated)


if __name__ == "__main__":
    main()
