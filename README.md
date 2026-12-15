# Filtered dark matter

Calculates the relic abundance of a dark matter particle χ. The DM is filtered at the border of a first order phase transition when it becomes massive when entering the broken phase bubble. The collision terms are for fermionic DM and they have been calculated outside of this code, with Mathematica. Relic abundace is computed with a Boltzmann equation. The code takes in parameters in units of GeV.

The final parts of the code have been specialied for calculating the DM relic abundace for deflagration-type transitions, which have an initial asymptotic expansion stage and a later droplet stage.

## Requirements

Requires numpy, scipy, numba, matplotlib and [PTtools](https://github.com/CFT-HY/pttools).

Install dependencies with:

```sh
   pip install -e .
```

Use a version of Python where libstdc++ has GLIBCXX_3.4.32 or newer, otherwise numbalsoda will fail. PTtools will run without numbalsoda (just slower), so if it fails, numbalsoda can be uninstalled.

## Usage

The calculations are perfomed in python file `filtering_diffA_boosted.py`. The important methods within are

* `find_T_vp_from_bubble`, which finds the plasma velocity v\_+ and the temperatures T_{+/-} for the bubble and the droplet
* `dm_abundance`, which calculates the DM abundance for one set of parameters
* `DM_bubble_droplet_comparison`, which calls `dm_abundance` for both the bubble and droplet stages of a specific deflagration transition and calculates the total DM

There are also some specialised codes.

1. Calculating relic abundance for a range of m\_χ values for given v\_wall, α\_n, T\_nuc. Saves the results as as `.pickle` file.

    ```sh
    python calculate_dm_range.py -v <wall velocity> -a <alpha_n> -T <nucleation temperature (GeV)>
    ```

    There are also optional arguments. The full list of parameters:

    ```text
      -h, --help            show this help message and exit
      -v, --vwall           wall velocity
      -a, --alpha_n         strength of the transition
      -T, --temperature     Nucleation temperature (in GeV)
      -s, --savefile        File where results are saved
                            Optional, default "./".
      -f, --Toutd_frac      Make droplet stage symmetric temperature higher
                            Optional, default None
      -u, --mchi_upper      Upper limit of the range of mchi
                            Optional, default 45
      -c, --channels        Numbers of collision term channels eg. '134'
                            Optional, default None
      --sameT               Set temperatures inside and outside to T_nuc
    ```

    The channels of the collision terms are:

    - '1': χχ̄ → χχ̄ 
    - '2': χφ → χφ
    - '3': χχ → χχ
    - '4': χχ̄ → φφ

2. Scaning the abundance at a specific v_wall from T = 10…10⁶ GeV for the smallest and largest α\_n. The code iteratively finds a suitable range of m\_χ such that the observed relic abundance can be found in the range. Saves the results as as two `.pickle` files, one for each alpha\_n.

    ```sh
    python scan_dm.py -v <wall velocity> [-s <savefile>]
    ```

3. Finding the m\_χ(T\_n) curves that give the observed relic abundance Ω h² = 0.12 from the result pickels made by `scan_dm.py`. It also plots them and the droplet-to-bubble abundance ratio. Takes as arguments any number of scan pickles.

    ```sh
    python res_scan/find_right_dm_vw_alphan_plot4.py <scan pickle> [<scan pickle> ...]
    ```


