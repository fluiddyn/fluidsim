"""Kolmogorov law 3d (:mod:`fluidsim.base.output.kolmo_law`)
==============================================================

Provides:

.. autoclass:: KolmoLaw
   :members:
   :private-members:

"""

import os

import numpy as np
import h5py
import matplotlib.pyplot as plt
from warnings import warn


from fluiddyn.util import mpi

from fluidsim.base.output.base import SpecificOutput
from fluidsim.operators.coord_system3d import CoordSystem3DConverter
from fluidsim.operators.spatial_average3d import SpatialAverage


class KolmoLaw(SpecificOutput):
    r"""Kolmogorov law 3d.

    .. |J| mathmacro:: {\mathbf J}
    .. |Jk| mathmacro:: {\mathbf J_K}
    .. |Jp| mathmacro:: {\mathbf J_P}
    .. |v| mathmacro:: {\mathbf v}
    .. |x| mathmacro:: {\mathbf x}
    .. |r| mathmacro:: {\mathbf r}
    .. |Sum| mathmacro:: \sum_{\mathbf k}
    .. |bnabla| mathmacro:: \boldsymbol{\nabla}
    .. |Int| mathmacro:: \displaystyle\int
    .. |epsK| mathmacro:: \varepsilon_K
    .. |epsA| mathmacro:: \varepsilon_A
    .. |dd| mathmacro:: \mathrm{d}

    We want to test the prediction :

    .. math::

        \bnabla \cdot \left( \Jk + \Jp \right) = -4 \left( \epsK + \epsA \right),

    where

    .. math::

        \Jk(\r) \equiv
          \left\langle | \delta \v |^2 \delta \v \right\rangle_\x, \\
        \Jp(\r) \equiv
          \frac{1}{N^2} \left\langle | \delta b |^2 \delta \v \right\rangle_\x.

    This output computes and saves the components of the vectors :math:`\J_\alpha`
    averaged over the azimuthal angle (i.e. as a function of :math:`r_h` and :math:`r_v`),
    as well as radially averaged (as a function of :math:`r`).

    """

    _tag = "kolmo_law"
    _name_file = _tag + ".h5"

    @classmethod
    def _complete_params_with_default(cls, params):
        params.output.periods_save._set_attrib(cls._tag, 0)

    def __init__(self, output):
        params = output.sim.params

        try:
            period_save = params.output.periods_save.kolmo_law
        except AttributeError:
            period_save = 0.0

        if params.ONLY_COARSE_OPER:
            self.coord_conv = None
            self.spatial_avg = None
            period_save = 0.0

        if period_save == 0.0:
            super().__init__(output, period_save=0, arrays_1st_time=None)
            return

        # Get local coordinates
        X, Y, Z = output.sim.oper.get_XYZ_loc()
        Lx, Ly, Lz = params.oper.Lx, params.oper.Ly, params.oper.Lz

        # Initialize coordinate converter and spatial average operators
        self.coord_conv = CoordSystem3DConverter(
            X, Y, Z, Lx, Ly, Lz, shift_origin=True
        )

        ratio_dr_to_dx = 1.0
        ratio_drh_to_dx = 1.0
        ratio_drv_to_dx = 1.0

        self.spatial_avg = SpatialAverage(
            output.sim.oper,
            dr=ratio_dr_to_dx,
            drh=ratio_drh_to_dx,
            dz=ratio_drv_to_dx,
            shift_origin=True,
        )

        # Store bin centers for saving
        arrays_1st_time = {
            "r_store": self.spatial_avg.r_centers,
            "rh_store": self.spatial_avg.rho_centers,
            "rv_store": self.spatial_avg.z_centers,
        }

        super().__init__(
            output,
            period_save=period_save,
            arrays_1st_time=arrays_1st_time,
        )

    def _init_files(self, arrays_1st_time=None):
        if self.spatial_avg is None and self.coord_conv is None:
            return

        result = self.compute()

        if mpi.rank == 0:
            if not os.path.exists(self.path_file):
                self._create_file_from_dict_arrays(
                    self.path_file, result, arrays_1st_time
                )
                self.nb_saved_times = 1
            else:
                with h5py.File(self.path_file, "r") as file:
                    dset_times = file["times"]
                    self.nb_saved_times = dset_times.shape[0] + 1
                self._add_dict_arrays_to_file(self.path_file, result)

        self.t_last_save = self.sim.time_stepping.t

    def _online_save(self):
        """Save the values at one time."""
        if self.spatial_avg is None and self.coord_conv is None:
            return

        tsim = self.sim.time_stepping.t
        if tsim - self.t_last_save >= self.period_save:
            self.t_last_save = tsim
            result = self.compute()

            if mpi.rank == 0:
                self._add_dict_arrays_to_file(self.path_file, result)
                self.nb_saved_times += 1

    def _add_averages(self, out, key, field):
        """Compute radial and azimuthal averages of `field` and store them."""
        _, out[f"{key}_r"] = self.spatial_avg.compute_radial_average(field)
        _, _, out[f"{key}_hv"] = self.spatial_avg.compute_azimuthal_average(field)

    def compute(self):
        """Compute the Kolmogorov law quantities at one time."""

        averaged_results = {}

        state = self.sim.state
        params = self.sim.params
        state_phys = state.state_phys
        state_spect = state.state_spect
        keys_state_phys = state.keys_state_phys

        fft = self.sim.oper.fft
        kx = self.sim.oper.Kx
        ky = self.sim.oper.Ky
        kz = self.sim.oper.Kz

        letters = "xyz"
        fft_vi = [state_spect.get_var(f"v{letter}_fft") for letter in letters]
        vel = [state_phys.get_var(f"v{letter}") for letter in letters]

        K = np.square(vel[0])
        for v in vel[1:]:
            K += np.square(v)
        fft_K_conj = fft(K)
        del K
        np.conjugate(fft_K_conj, out=fft_K_conj)

        if "b" in keys_state_phys:
            nrj_tot_A, nrj_tot_Kz, nrj_tot_Khr, nrj_tot_Khd = (
                self.output.compute_energies()
            )
            E_k_mean = nrj_tot_Kz + nrj_tot_Khr + nrj_tot_Khd
        else:
            E_k_mean = self.output.compute_energy()

        Jk_r_fft = [None] * 3
        for ind_i in range(3):
            tmp = fft_vi[ind_i] * fft_K_conj
            tmp *= 2
            for ind_j in range(3):
                fft_vjvi = fft(vel[ind_i] * vel[ind_j])
                np.conjugate(fft_vjvi, out=fft_vjvi)
                fft_vjvi *= fft_vi[ind_j]
                fft_vjvi *= 4
                tmp += fft_vjvi
                del fft_vjvi
            tmp.real = 0
            Jk_r_fft[ind_i] = tmp
        del fft_K_conj, tmp

        # Compute divergence of J_k
        divJk_fft = kx * Jk_r_fft[0]
        divJk_fft += ky * Jk_r_fft[1]
        divJk_fft += kz * Jk_r_fft[2]
        divJk_fft *= 1j

        divJk = self.sim.oper.ifft(divJk_fft)
        del divJk_fft
        self._add_averages(averaged_results, "divJ_k", divJk)
        del divJk

        # Convert to real space
        Jk_r = [self.sim.oper.ifft(Jk_r_fft[i]) for i in range(3)]

        del Jk_r_fft

        # Project onto coordinate system bases using CoordSystem3DConverter
        Jl_k = self.coord_conv.compute_radial_component(*Jk_r)
        self._add_averages(averaged_results, "Jl_k", Jl_k)
        del Jl_k

        # Azimuthal and radial averages

        Jh_k, Jt_k, Jv_k = self.coord_conv.compute_cylindrical_components(*Jk_r)
        del Jt_k, Jk_r
        self._add_averages(averaged_results, "Jh_k", Jh_k)
        del Jh_k
        self._add_averages(averaged_results, "Jv_k", Jv_k)
        del Jv_k

        # Compute second-order structure function
        val = sum(fft_vi[i] * fft_vi[i].conj() for i in range(3))
        S2_k_r = 4 * E_k_mean - 2 * self.sim.oper.ifft(val)
        del val
        self._add_averages(averaged_results, "S2_k", S2_k_r)
        del S2_k_r

        # If buoyancy field exists, compute J_p
        if "b" in keys_state_phys:
            b = state_phys.get_var("b")
            fft_b = state_spect.get_var("b_fft")
            b2 = b * b
            fft_b2_conj = fft(b2)
            np.conjugate(fft_b2_conj, out=fft_b2_conj)
            del b2

            # Compute mean buoyancy variance
            E_b_mean = nrj_tot_A * params.N**2

            # Compute J_p
            Jp_r_fft = [None] * 3

            for ind_i in range(3):
                mom = fft(b * vel[ind_i])
                np.conjugate(mom, out=mom)
                mom *= fft_b
                mom *= 4
                tmp2 = fft_b2_conj * fft_vi[ind_i]
                tmp2 *= 2
                mom += tmp2
                del tmp2
                mom.real = 0
                mom /= params.N**2
                Jp_r_fft[ind_i] = mom
            del fft_b2_conj, mom

            # Divergence of J_p
            divJp_fft = kx * Jp_r_fft[0]
            divJp_fft += ky * Jp_r_fft[1]
            divJp_fft += kz * Jp_r_fft[2]
            divJp_fft *= 1j

            divJp = self.sim.oper.ifft(divJp_fft)
            del divJp_fft
            self._add_averages(averaged_results, "divJ_p", divJp)
            del divJp

            # S2_p
            src = fft_b * fft_b.conj()
            S2_p_r = (4 * E_b_mean - 2 * self.sim.oper.ifft(src)) / (params.N**2)
            del src
            self._add_averages(averaged_results, "S2_p", S2_p_r)
            del S2_p_r

            # Convert to real space
            Jp_r = [self.sim.oper.ifft(Jp_r_fft[i]) for i in range(3)]

            del Jp_r_fft

            Jl_p = self.coord_conv.compute_radial_component(*Jp_r)
            self._add_averages(averaged_results, "Jl_p", Jl_p)
            del Jl_p

            Jh_p, Jt_p, Jv_p = self.coord_conv.compute_cylindrical_components(
                *Jp_r
            )
            del Jt_p, Jp_r
            self._add_averages(averaged_results, "Jh_p", Jh_p)
            del Jh_p
            self._add_averages(averaged_results, "Jv_p", Jv_p)
            del Jv_p

        return averaged_results

    def load_temp_average(self, keys=None, tmin=None, tmax=None):
        """Load selected data and time average."""
        results = {}

        with h5py.File(self.path_file, "r") as file:
            times = file["times"][...]

            if keys is None:
                keys = [
                    k
                    for k in file.keys()
                    if not any(
                        k.startswith(begin) for begin in ["r", "info_", "times"]
                    )
                ]

            # Determine time range
            if tmax is None:
                tmax = times.max()
                imax_plot = np.argmax(times)
            else:
                imax_plot = np.argmin(abs(times - tmax))
                tmax = times[imax_plot]

            if tmin is None:
                tmin = times.min()
                imin_plot = np.argmin(times)
            else:
                imin_plot = np.argmin(abs(times - tmin))
                if imin_plot == imax_plot:
                    if imin_plot == 0:
                        imax_plot += 1
                        tmax = times[imax_plot]
                    else:
                        imin_plot -= 1
                tmin = times[imin_plot]

            # Load and average data
            for key in keys:
                results[key] = np.mean(file[key][imin_plot:imax_plot], axis=0)

        return results, tmin, tmax

    def _plot_scales(
        self,
        ax,
        eta,
        l_O,
        L_int,
        L_b,
        lambda_T,
        axis_min,
        axis_max,
        dim=2,
        ani=True,
        logscale=False,
        polar=False,
    ):
        eta_norm = eta / eta
        to_plot = [
            (eta_norm, "darkorange", r"$\eta$"),
            (L_int, "r", r"$L$"),
        ]
        if ani:
            to_plot += [(l_O, "b", r"$l_O$")]
        else:
            to_plot += [(lambda_T, "k", r"$\lambda$")]

        if polar:
            for length, color, label in to_plot:
                if length > 0:
                    theta_circle = np.linspace(0, np.pi / 2, 200)
                    log_r_circle = np.full_like(theta_circle, np.log10(length))
                    if length < axis_max and length > axis_min:
                        ax.plot(
                            theta_circle,
                            log_r_circle,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            label=label,
                        )

            if ani:
                if np.log10(L_b) < axis_max and np.log10(L_b) > axis_min:
                    ax.plot(
                        np.pi / 2,
                        np.log10(L_b),
                        "o",
                        color="g",
                        markersize=4,
                        label=r"$L_b$",
                    )
                if (
                    np.log10(lambda_T) < axis_max
                    and np.log10(lambda_T) > axis_min
                ):
                    ax.plot(
                        0,
                        np.log10(lambda_T),
                        "o",
                        color="k",
                        markersize=4,
                        label=r"$\lambda$",
                    )

        elif logscale:
            theta = np.linspace(1e-3, np.pi / 2 - 1e-3, 1000)
            for length, color, label in to_plot:
                if length < axis_max and length > axis_min:
                    rh = length * np.cos(theta)
                    rv = length * np.sin(theta)
                    mask = (rh > 0) & (rv > 0)
                    if dim == 2:
                        ax.plot(
                            rh[mask],
                            rv[mask],
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            label=label,
                        )
                    else:
                        ax.axvline(
                            x=length,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            label=label,
                        )
            if ani:
                if L_b < axis_max and L_b > axis_min:
                    if dim == 2:
                        ax.axhline(
                            y=L_b,
                            color="g",
                            linestyle=":",
                            linewidth=1.0,
                            label=r"$L_b$",
                        )
                    else:
                        ax.axvline(
                            x=L_b,
                            color="g",
                            linestyle=":",
                            linewidth=1.0,
                            label=r"$L_b$",
                        )
                if lambda_T < axis_max and lambda_T > axis_min:
                    ax.axvline(
                        x=lambda_T,
                        color="k",
                        linestyle=":",
                        linewidth=1.0,
                        label=r"$\lambda$",
                    )

        else:
            theta = np.linspace(0, np.pi / 2, 100)
            for length, color, label in to_plot:
                if length < axis_max and length > axis_min:
                    rh = length * np.cos(theta)
                    rv = length * np.sin(theta)
                    if dim == 2:
                        ax.plot(
                            rh,
                            rv,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            label=label,
                        )
                    else:
                        ax.axvline(
                            x=length,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            label=label,
                        )
            if ani:
                if L_b < axis_max and L_b > axis_min:
                    if dim == 2:
                        ax.axhline(
                            y=L_b,
                            color="g",
                            linestyle=":",
                            linewidth=1.0,
                            label=r"$L_b$",
                        )
                    else:
                        ax.axvline(
                            x=L_b,
                            color="g",
                            linestyle=":",
                            linewidth=1.0,
                            label=r"$L_b$",
                        )
                if lambda_T < axis_max and lambda_T > axis_min:
                    ax.axvline(
                        x=lambda_T,
                        color="k",
                        linestyle=":",
                        linewidth=1.0,
                        label=r"$\lambda$",
                    )

    def plot_radial_dependencies(
        self,
        tmin=None,
        tmax=None,
        coef_comp3=1,
        coef_comp2=2 / 3,
        which_plot="div_J",
        epsilon=None,
        save=False,
        use_title=True,
    ):
        """Plot radial dependencies of Kolmogorov law quantities.

        Parameters
        ----------
        tmin, tmax : float or None, default None
            Time window over which the fields are averaged.
        coef_comp3 : float, default 1
            Exponent compensating J_L by (r*epsilon)**coef_comp3.
        coef_comp2 : float, default 2/3
            Exponent compensating S_2 by (r*epsilon)**coef_comp2.
        which_plot : str, default "div_J"
            Quantity to plot: "J" (compensated J_L), "div_J" (compensated
            divergence) or "S2" (compensated second-order structure function).
        epsilon : float or None, default None
            Dissipation rate; computed from spatial means if None.
        save : bool, default False
            Save the figure as a png.
        """
        self._raise_parallel_error("plot_radial_dependencies")

        state = self.sim.state
        params = self.sim.params
        keys_state_phys = state.keys_state_phys

        keys = [
            "S2_k_r",
            "divJ_k_r",
            "Jl_k_r",
        ]
        if "b" in keys_state_phys:
            keys.extend(["S2_p_r", "divJ_p_r", "Jl_p_r"])

        to_plot, tmin, tmax = self.load_temp_average(keys, tmin, tmax)

        dimless_num = self.sim.output.spatial_means.get_dimless_numbers_averaged(
            tmin=tmin, tmax=tmax
        )["dimensional"]
        try:
            eta = dimless_num["eta"]
        except KeyError:
            warn("KeyError: 'eta' not available; eta is set to unity")
            eta = 1
        if epsilon is None:
            epsilon = dimless_num["epsK"]
            if "b" in keys_state_phys:
                epsilon += dimless_num["epsA"]
        EK = dimless_num["EKh"] + dimless_num["EKz"]
        if "b" in keys_state_phys:
            EA = dimless_num["EA"]

        if "b" in keys_state_phys:
            N = params.N
            title = f"$N_x={params.oper.nx}, N={N}$"
            l_O = np.sqrt(epsilon / N**3) / eta
            EKh = dimless_num["EKh"]
            u_h = np.sqrt(EKh)
            L_b = u_h / N / eta
            ani = True
        else:
            title = f"$N_x={params.oper.nx}$"
            l_O = None
            L_b = None
            ani = False

        EK = dimless_num["EKh"] + dimless_num["EKz"]
        u_rms = np.sqrt(2 * EK / 3)
        L_int = u_rms**3 / epsilon / eta
        lambda_T = u_rms * np.sqrt(15 * params.nu_2 / epsilon) / eta

        with h5py.File(self.path_file, "r") as file:
            r_store = np.array(file["r_store"])

        # Compensated plots
        Jl_k_comp = -to_plot["Jl_k_r"] / ((r_store * epsilon) ** coef_comp3)
        divJ_k = -to_plot["divJ_k_r"] / (4 * epsilon)
        S2_k_comp = to_plot["S2_k_r"] / ((r_store * epsilon) ** coef_comp2)

        # Theoretical values
        Jl_k_th = 4 / 3 * np.ones_like(r_store)
        S2_k_th = 22 / 3 * np.ones_like(r_store)
        EK_array = EK * np.ones_like(r_store)
        if "b" in keys_state_phys:
            EA_array = EA * np.ones_like(r_store)

        if "b" in keys_state_phys:
            Jl_p_comp = -to_plot["Jl_p_r"] / (r_store**coef_comp3)
            divJ_p = -to_plot["divJ_p_r"] / (4 * epsilon)
            S2_p_comp = to_plot["S2_p_r"] / (r_store**coef_comp2)

        match which_plot:
            case "J":
                fig1, ax1 = self.output.figure_axe()
                ax1.set_ylabel(r"$-J_L(r)/r\epsilon$", fontsize="x-large")
                ax1.plot(r_store[1:] / eta, Jl_k_comp[1:], "r", label="$J_{K,L}$")
                if "b" in keys_state_phys:
                    ax1.plot(
                        r_store[1:] / eta,
                        Jl_p_comp[1:],
                        "b",
                        label="$J_{P,L}$",
                    )
                    ax1.plot(
                        r_store[1:] / eta,
                        Jl_k_comp[1:] + Jl_p_comp[1:],
                        "k",
                        label="$J_L = J_{K,L} + J_{P,L}$",
                    )
                ax1.plot(
                    r_store[1:] / eta, Jl_k_th[1:], "g--", label="4/3 theoretical"
                )
                if use_title:
                    ax1.set_title(
                        f"$-J_L(r)/r\\epsilon$, {title}", fontsize="x-large"
                    )
                ax1.set_xlabel(r"$r/\eta$", fontsize="x-large")
                ax1.set_xscale("log")
                ax1.set_yscale("log")
                self._plot_scales(
                    ax1,
                    eta,
                    l_O,
                    L_int,
                    L_b,
                    lambda_T,
                    axis_min=0,
                    axis_max=1e3,
                    dim=1,
                    ani=ani,
                )
                ax1.legend()
                ax1.set_xlim(xmax=1e3)
                ax1.set_ylim(ymin=1e-1)
                plt.tight_layout()
                if save:
                    plt.savefig("J_L_r_compensate.png", dpi=300)

            case "div_J":
                fig2, ax2 = self.output.figure_axe()
                ax2.set_ylabel(
                    r"$-\nabla \cdot J_L(r)/4\epsilon$", fontsize="x-large"
                )
                ax2.plot(
                    r_store[1:] / eta,
                    divJ_k[1:],
                    "r",
                    label="$\\nabla \\cdot J_{K,L}$",
                )
                if "b" in keys_state_phys:
                    ax2.plot(
                        r_store[1:] / eta,
                        divJ_p[1:],
                        "b",
                        label="$\\nabla \\cdot J_{P,L}$",
                    )
                    ax2.plot(
                        r_store[1:] / eta,
                        divJ_p[1:] + divJ_k[1:],
                        "k",
                        label="$\\nabla \\cdot J_L = \\nabla \\cdot (J_{K,L} + J_{P,L})$",
                    )
                ax2.plot(
                    r_store[1:] / eta,
                    np.ones_like(r_store[1:]),
                    "g--",
                    label="1 theoretical",
                )
                if use_title:
                    ax2.set_title(
                        f"$-\\nabla \\cdot J_L(r)/4\\epsilon$, {title}",
                        fontsize="x-large",
                    )
                ax2.set_xlabel(r"$r/\eta$", fontsize="x-large")
                ax2.set_xscale("log")
                ax2.set_yscale("log")
                self._plot_scales(
                    ax2,
                    eta,
                    l_O,
                    L_int,
                    L_b,
                    lambda_T,
                    axis_min=0,
                    axis_max=1e3,
                    dim=1,
                    ani=ani,
                )
                ax2.legend()
                ax2.set_xlim(xmax=1e3)
                ax2.set_ylim(ymin=1e-1)
                plt.tight_layout()
                if save:
                    plt.savefig("divJ_L_r_comp.png", dpi=300)

            case "S2":
                fig3, ax3 = self.output.figure_axe()
                ax3.set_ylabel(
                    r"$S_2(r)/(r^{2/3}\epsilon^{2/3})$", fontsize="x-large"
                )
                ax3.plot(r_store[1:] / eta, S2_k_comp[1:], "r", label="$S_2^K$")
                if "b" in keys_state_phys:
                    ax3.plot(
                        r_store[1:] / eta, S2_p_comp[1:], "b", label="$S_2^P$"
                    )
                    ax3.plot(
                        r_store[1:] / eta,
                        EA_array[1:],
                        color="gray",
                        linestyle="--",
                        label=r"$E_A$",
                    )
                ax3.plot(
                    r_store[1:] / eta,
                    S2_k_th[1:],
                    "g:",
                    label="22/3 theoretical",
                )
                ax3.plot(r_store[1:] / eta, EK_array[1:], "k--", label=r"$E_K$")
                if use_title:
                    ax3.set_title(
                        f"$S_2(r)/(r^{{2/3}}\\epsilon^{{2/3}})$, {title}",
                        fontsize="x-large",
                    )
                ax3.set_xlabel(r"$r/\eta$", fontsize="x-large")
                ax3.set_xscale("log")
                ax3.set_yscale("log")
                self._plot_scales(
                    ax3,
                    eta,
                    l_O,
                    L_int,
                    L_b,
                    lambda_T,
                    axis_min=0,
                    axis_max=1e3,
                    dim=1,
                    ani=ani,
                )
                ax3.legend()
                ax3.set_xlim(xmax=1e3)
                ax3.set_ylim(ymin=1e-2)
                plt.tight_layout()
                if save:
                    plt.savefig("S2_r_comp.png", dpi=300)

            case _:
                raise ValueError(
                    f"Field {which_plot} not available. "
                    f"Available fields: {', '.join(keys)}"
                )
        plt.show()

    def plot_Jhv_vector(
        self,
        tmin=None,
        tmax=None,
        which_plot="JK",
        axes=None,
        num_vectors=None,
        polar=False,
        grid=False,
        disk=0.25,
        epsilon=None,
        theory=False,
        ani_param=1,
        divJ=None,
        i_r=None,
        min_iso=0.9,
        max_iso=1.1,
        r_inertial_min=None,
        r_inertial_max=None,
        rescale_vaxis=False,
        normalization=None,
        cmap="plasma",
        save=False,
        use_title=True,
    ):
        """Plot vector field of J in (rho, z) plane.

        Parameters
        ----------
        tmin, tmax : float or None, default None
            Time window over which the fields are averaged.
        which_plot : str, default "JK"
            Field to plot: "JK", "JP", "J".
        axes : matplotlib.axes.Axes or None, default None
            Existing axes to draw the vectors on.
        num_vectors : int, bool or NonType, default None
            Target number of arrows per axis (per decade in log-polar).
            12 if None and all vectors if False.
        polar : bool, default False
            Use log-polar axes.
        grid : bool, default False
            Use grid for log-polar plots.
        disk : float, default 0.25
            Desired proportion of the log-polar disk (0.25 is quarter, 0.5
            half and 1 is full).
        epsilon : float or None, default None
            Dissipation rate; computed from spatial means if None.
        theory : bool, default False
            If True, draw streamlines of J and the iso-lines
            r_v = beta * r_h**alpha instead of arrows.
        ani_param : float or None, default 1
            Anisotropy exponent of the theoretical field. If None, it is
            fitted on the inertial range (divJ is then required).
        divJ : ndarray or None, default None
            Compensated -div(J)/(4*epsilon) field. Required if ani_param is
            None (defines the inertial range); also drawn as contours.
        rescale_vaxis : bool, default False
            rescale r_v -> alpha*r_v and normalize vectors by
            the theoretical norm.
        normalization : {None, "vec", "r"}, default None
            Weighting of the alpha fit (only if ani_param is None). None: raw
            squared differences; "vec": unit-normalized (direction only);
            "r": weighted by 1/r^2.
        cmap : str, default "plasma"
            Colormap used to color the arrows by amplitude.
        save : bool, default False
            Save the figure as a png.

        Returns
        -------
        float
            The fitted anisotropy exponent, only if ani_param is None.
        """

        self._raise_parallel_error("plot_Jhv_vector")

        state = self.sim.state
        keys_state_phys = state.keys_state_phys
        params = self.sim.params

        dimless_num = self.sim.output.spatial_means.get_dimless_numbers_averaged(
            tmin=tmin, tmax=tmax
        )["dimensional"]
        try:
            eta = dimless_num["eta"]
        except KeyError:
            warn("KeyError: 'eta' not available; eta is set to unity")
            eta = 1
        if epsilon is None:
            epsilon = dimless_num["epsK"]
            if "b" in keys_state_phys:
                epsilon += dimless_num["epsA"]

        if "b" in keys_state_phys:
            N = params.N
            title = f"$N_x={params.oper.nx}, N={N}$"
            l_O = np.sqrt(epsilon / N**3) / eta
            EKh = dimless_num["EKh"]
            u_h = np.sqrt(EKh)
            L_b = u_h / N / eta
            ani = True
        else:
            title = f"$N_x={params.oper.nx}$"
            l_O = None
            L_b = None
            ani = False

        EK = dimless_num["EKh"] + dimless_num["EKz"]
        u_rms = np.sqrt(2 * EK / 3)
        L_int = u_rms**3 / epsilon / eta
        lambda_T = u_rms * np.sqrt(15 * params.nu_2 / epsilon) / eta

        keys = ["Jh_k_hv", "Jv_k_hv"]
        if "b" in keys_state_phys:
            keys.extend(["Jh_p_hv", "Jv_p_hv"])

        to_plot, _, _ = self.load_temp_average(keys, tmin, tmax)
        with h5py.File(self.path_file, "r") as file:
            rh_store = np.array(file["rh_store"])
            rv_store = np.array(file["rv_store"])

        RH, RV = np.meshgrid(rh_store, rv_store)
        RH /= eta

        RV /= eta

        Jk_v = to_plot["Jv_k_hv"]
        Jk_h = to_plot["Jh_k_hv"]
        if "b" in keys_state_phys:
            Jp_v = to_plot["Jv_p_hv"]
            Jp_h = to_plot["Jh_p_hv"]

        axis_max = 100
        axis_min = 1

        rows = (RV[:, 0] > axis_min) & (RV[:, 0] < axis_max)
        cols = (RH[0, :] > axis_min) & (RH[0, :] < axis_max)
        RH_sub = RH[np.ix_(rows, cols)]
        RV_sub = RV[np.ix_(rows, cols)]

        if num_vectors is False:
            ratio_vectors = 1
        else:
            if num_vectors is None:
                num_vectors = 12
            ratio_vectors = int(np.shape(RV_sub)[1] / num_vectors)

        # if ani_param is None:
        #     if divJ is None:
        #         raise ValueError("divJ or ani_param should be not None")
        #     inertial_range = (divJ >= min_iso) & (divJ <= max_iso)

        use_r_range = r_inertial_min is not None and r_inertial_max is not None

        if ani_param is None and i_r is None:
            if use_r_range:
                R_grid = np.hypot(RH[1:], RV[1:])
                inertial_range = (R_grid >= r_inertial_min) & (
                    R_grid <= r_inertial_max
                )
            elif divJ is not None:
                inertial_range = (divJ >= min_iso) & (divJ <= max_iso)
            else:
                raise ValueError(
                    "divJ, (r_inertial_min, r_inertial_max), ani_param or inertial_range "
                    "should be not None"
                )

        if i_r is not None:
            inertial_range = i_r[1:] if i_r.shape[0] == RH.shape[0] else i_r

        def _plot(
            j_v,
            j_h,
            type_plot="_K",
            theory=False,
            polar=polar,
            axis_min=axis_min,
            axis_max=axis_max,
            axes=axes,
            ani_param=ani_param,
            num_vectors=num_vectors,
        ):
            if use_title:
                tmp_title = rf", {title}"
            else:
                tmp_title = ""
            full_title = (
                rf"$\mathbf{{J}}{type_plot}(r_h,r_v)/4\epsilon${tmp_title}"
            )
            if rescale_vaxis:
                full_title = rf"$\mathbf{{J}}{type_plot}(r_h,r_v)/(4\epsilon \| \mathbf{{J}}_{{th}} \|)${tmp_title}"
            save_name_file = f"J{type_plot}_vector_hv"

            if axes is None:
                if polar:
                    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
                else:
                    fig, ax = self.output.figure_axe()
                    ax.set_aspect("equal", "box")
                cmap_obj = plt.get_cmap(cmap).copy()
            else:
                ax = axes
            width = 0.003
            headwidth = 4.6
            headlength = 3.5
            headaxislength = 2.5
            scale = None

            if ani_param is None:
                rh = RH[1:][inertial_range].ravel()
                rv = RV[1:][inertial_range].ravel()
                jh = j_h[1:][inertial_range].ravel()
                jv = j_v[1:][inertial_range].ravel()

                r2 = rh**2 + rv**2

                def chi2(alpha):
                    Jth_h = -rh / (alpha + 2)
                    Jth_v = -alpha * rv / (alpha + 2)
                    match normalization:
                        case None:
                            result = np.sum((jh - Jth_h) ** 2 + (jv - Jth_v) ** 2)
                        case "vec":
                            norm_j = np.sqrt(jh**2 + jv**2)
                            norm_j_th = np.sqrt(Jth_h**2 + Jth_v**2)
                            result = np.sum(
                                (
                                    (jh / norm_j - Jth_h / norm_j_th) ** 2
                                    + (jv / norm_j - Jth_v / norm_j_th) ** 2
                                )
                            )
                        case "r":
                            result = np.sum(
                                ((jh - Jth_h) ** 2 + (jv - Jth_v) ** 2) / r2
                            )
                    return result

                alphas = np.linspace(-1.5, 1.5, 10000)
                scores = np.array([chi2(a) for a in alphas])
                aniso_param = alphas[np.argmin(scores)]
                print(f"{aniso_param=}")
            else:
                aniso_param = ani_param

            alpha_ani = aniso_param if rescale_vaxis else 1.0

            if rescale_vaxis:
                if aniso_param != 1:
                    full_title += rf", $\alpha = {round(aniso_param, 2)}$"
                save_name_file += "_rv_rescaled"
                J_h_theory = -RH / (aniso_param + 2)
                J_v_theory = -(aniso_param * RV) / (aniso_param + 2)

                J_h_theory *= eta
                J_v_theory *= eta

                norm_th = np.sqrt(J_h_theory**2 + J_v_theory**2)
                norm_th = np.where(norm_th != 0, norm_th, 1e-10)

            ax.set_title(full_title, fontsize="x-large")

            if theory:
                save_name_file += "_with_theory"

                r_max = min(RH.max(), RV.max())
                r_min = max(RH.min(), RV.min())
                rh_line = np.linspace(r_min, r_max, 100)

                num_r = max(5, int((50 / (abs(aniso_param) + 0.1) / 2)))

                rv_at_rmax = np.linspace(r_min, r_max, num_r)
                C_consts_right = rv_at_rmax / r_max**aniso_param
                rh_at_rvmax = np.linspace(r_min, r_max, num_r)
                C_consts_top = r_max / rh_at_rvmax**aniso_param
                C_consts = np.unique(
                    np.concatenate([C_consts_right, C_consts_top])
                )
                for i, C_const in enumerate(C_consts):
                    rv_line = C_const * rh_line**aniso_param
                    mask = (rv_line >= r_min) & (rv_line <= r_max)
                    if mask.sum() < 2:
                        continue
                    label_plot = (
                        rf"$r_v = \beta\, r_h^{{{aniso_param}}}$"
                        if i == 0
                        else None
                    )
                    ax.plot(
                        rh_line[mask],
                        rv_line[mask],
                        "k-",
                        linewidth=0.8,
                        alpha=0.5,
                        label=label_plot,
                    )
                quiv = ax.streamplot(
                    RH[0, :],
                    RV[:, 0],
                    j_h,
                    j_v,
                    density=2.5,
                    color="r",
                    linewidth=0.8,
                    broken_streamlines=False,
                )
                ax.plot([], [], color="r", linewidth=0.8, label=r"$\mathbf{J}$")
            else:
                Maps = np.sqrt(j_h**2 + j_v**2)
                if rescale_vaxis:
                    j_h /= norm_th
                    j_v /= norm_th
                    Maps /= norm_th
                j_h_plot, j_v_plot = (
                    j_h[np.ix_(rows, cols)],
                    j_v[np.ix_(rows, cols)],
                )
                Maps = Maps[np.ix_(rows, cols)]
                if polar:
                    if num_vectors is None:
                        num_vectors = 20
                    n_dec = np.log10(RH_sub[0, :].max() + 1e-14) - np.log10(
                        RH_sub[0, :][RH_sub[0, :] > 0].min()
                    )
                    min_log_step = n_dec / num_vectors

                    cell_h = np.round(
                        np.log10(RH_sub + 1e-14) / min_log_step
                    ).astype(int)
                    cell_v = np.round(
                        np.log10(np.abs(RV_sub) + 1e-14) / min_log_step
                    ).astype(int)
                    sign_v = np.sign(RV_sub).astype(int)
                    pairs = np.stack(
                        [cell_h.ravel(), cell_v.ravel(), sign_v.ravel()],
                        axis=1,
                    )
                    _, idx = np.unique(pairs, axis=0, return_index=True)
                    keep = np.zeros(RH_sub.size, dtype=bool)
                    keep[idx] = True
                    keep = keep.reshape(RH_sub.shape)

                    j_h_plot = j_h_plot[keep]
                    j_v_plot = j_v_plot[keep]
                    RH_m = RH_sub[keep]
                    RV_m = RV_sub[keep]
                    Maps = Maps[keep]

                    R_full = np.sqrt(RH_m**2 + (alpha_ani * RV_m) ** 2)
                    Theta = np.arctan2(alpha_ani * RV_m, RH_m)
                    log_R = np.log10(R_full + 1e-14)
                    pos_x, pos_y = Theta, log_R
                    save_name_file += "_polar"
                else:
                    angles_vec = np.radians(np.arange(5, 90, 5))
                    y_max = axis_max * alpha_ani

                    r_max_frame = np.hypot(axis_max, y_max)
                    radii = np.linspace(axis_min, r_max_frame, num_vectors)
                    Rg, Tg = np.meshgrid(radii, angles_vec)
                    pos_x = (Rg * np.cos(Tg)).ravel()
                    pos_y = (Rg * np.sin(Tg)).ravel()

                    inside = (
                        (pos_x >= axis_min)
                        & (pos_x <= axis_max)
                        & (pos_y >= axis_min * alpha_ani)
                        & (pos_y <= y_max)
                    )
                    pos_x, pos_y = pos_x[inside], pos_y[inside]

                    rh_t = pos_x
                    rv_t = pos_y / alpha_ani

                    rh_axis = RH_sub[0, :]
                    rv_axis = RV_sub[:, 0]
                    ih = np.clip(
                        np.searchsorted(rh_axis, rh_t), 0, rh_axis.size - 1
                    )
                    iv = np.clip(
                        np.searchsorted(rv_axis, rv_t), 0, rv_axis.size - 1
                    )

                    j_h_plot = j_h_plot[iv, ih]
                    j_v_plot = j_v_plot[iv, ih]
                    Maps = Maps[iv, ih]
                if axes is None:
                    quiv = ax.quiver(
                        pos_x,
                        pos_y,
                        j_h_plot,
                        j_v_plot,
                        Maps,
                        cmap=cmap_obj,
                        clim=(0.5, 1.2),
                        scale=scale,
                        width=width,
                        headwidth=headwidth,
                        headlength=headlength,
                        headaxislength=headaxislength,
                    )

                    cbar = fig.colorbar(quiv, ax=ax)
                    cbar.set_label("Amplitude", fontsize="x-large")
                else:
                    ax.quiver(
                        pos_x,
                        pos_y,
                        j_h_plot,
                        j_v_plot,
                        color="k",
                        scale=scale,
                        width=width,
                        headwidth=headwidth,
                        headlength=headlength,
                        headaxislength=headaxislength,
                        label=r"$\mathbf{J}$",
                    )
            if use_r_range:
                theta_arc = np.linspace(0, np.pi / 2, 200)
                for i_arc, r_arc in enumerate((r_inertial_min, r_inertial_max)):
                    rh_arc = r_arc * np.cos(theta_arc)
                    rv_arc = r_arc * np.sin(theta_arc)
                    if polar:
                        x_arc = np.arctan2(alpha_ani * rv_arc, rh_arc)
                        y_arc = np.log10(
                            np.hypot(rh_arc, alpha_ani * rv_arc) + 1e-14
                        )
                    else:
                        x_arc = rh_arc
                        y_arc = alpha_ani * rv_arc
                    ax.plot(
                        x_arc,
                        y_arc,
                        color="saddlebrown",
                        linestyle="--",
                        linewidth=1.0,
                        label="I-R" if i_arc == 0 else None,
                    )
            elif divJ is not None or i_r is not None:
                if polar:
                    x_axis = np.arctan2(alpha_ani * RV[1:], RH[1:])
                    y_axis = np.log10(
                        np.sqrt(RH[1:] ** 2 + (alpha_ani * RV[1:]) ** 2) + 1e-14
                    )
                else:
                    x_axis = RH[1:]
                    y_axis = RV[1:]
                if rescale_vaxis and not polar:
                    y_axis *= aniso_param
                if divJ is not None:
                    ax.contour(
                        x_axis,
                        y_axis,
                        divJ,
                        levels=[min_iso, max_iso],
                        colors="r",
                        linestyles="--",
                        linewidths=1.0,
                    )
                else:
                    ax.contour(
                        x_axis,
                        y_axis,
                        inertial_range.astype(float),
                        levels=[0.5],
                        colors="saddlebrown",
                        linestyle="--",
                        linewidth=1.0,
                        label="I-R",
                    )
            self._plot_scales(
                ax,
                eta,
                l_O,
                L_int,
                L_b,
                lambda_T,
                axis_min,
                axis_max,
                dim=2,
                ani=ani,
                polar=polar,
            )
            x_lines = np.linspace(axis_min, axis_max, 10)
            angles = np.arange(0, 90, 5)
            for angle in angles:
                coef = np.tan(np.radians(angle))
                if polar:
                    ax.plot(
                        np.full_like(x_lines, np.radians(angle)),
                        np.log10(x_lines + 1e-14),
                        color="gray",
                        linestyle="-",
                        alpha=0.4,
                    )
                else:
                    ax.plot(
                        x_lines,
                        coef * x_lines,
                        color="gray",
                        linestyle="-",
                        alpha=0.4,
                    )
            ax.legend(
                fontsize="x-large",
                loc="upper right",
                handlelength=0.5,
            )
            if polar:
                r_ticks = [1, 10, 100]
                ax.set_rticks([np.log10(r) for r in r_ticks])
                ax.set_yticklabels([str(r) for r in r_ticks])
                theta_mid = np.radians(90 - (360 + 40) * disk)
                r_mid = (
                    np.log10(axis_min if axis_min > 0 else 1) + np.log10(axis_max)
                ) / 2
                text_axial_axis = r"$r/\eta$"
                if rescale_vaxis:
                    text_axial_axis = r"$\hat{r}/\eta$"
                ax.text(
                    theta_mid,
                    r_mid,
                    text_axial_axis,
                    fontsize="x-large",
                    ha="center",
                    va="center",
                    rotation=0,
                )
                ax.set_thetamin(90 - 360 * disk)
                ax.set_thetamax(90)
                if divJ is not None:
                    ax.set_rmin(np.log10(axis_min if axis_min > 0 else 5))
                    ax.set_rmax(np.log10(100))
                else:
                    ax.set_rmin(np.log10(axis_min if axis_min > 0 else 1))
                    ax.set_rmax(np.log10(axis_max))
                ax.grid(grid)
            else:
                ax.set_xlabel(r"$r_h/\eta$", fontsize="x-large")
                RV_label = r"$r_v/\eta$"
                ax.set_ylim(ymin=axis_min, ymax=axis_max)
                if rescale_vaxis:
                    if aniso_param != 1:
                        RV_label = r"$\alpha r_v/\eta$"
                    ax.set_ylim(
                        ymin=axis_min * aniso_param, ymax=axis_max * aniso_param
                    )
                ax.set_ylabel(RV_label, fontsize="x-large")
                ax.set_xlim(xmin=axis_min, xmax=axis_max)
            plt.tight_layout()

            if save:
                save_name_file += ".png"
                plt.savefig(save_name_file, dpi=300)
            plt.show()
            return aniso_param

        if which_plot in ("J", "J_norm") and "b" not in keys_state_phys:
            which_plot = which_plot.replace("J", "JK")

        if which_plot in ("JP", "JP_norm") and "b" not in keys_state_phys:
            raise ValueError(
                f"Cannot plot '{which_plot}': buoyancy field 'b' is not present. "
                f"Available fields: {', '.join(keys)}"
            )

        match which_plot:
            case "JK":
                aniso_param = _plot(
                    Jk_v / (4 * epsilon),
                    Jk_h / (4 * epsilon),
                    type_plot="_K",
                    theory=theory,
                )

            case "JP":
                aniso_param = _plot(
                    Jp_v / (4 * epsilon),
                    Jp_h / (4 * epsilon),
                    type_plot="_P",
                    theory=theory,
                )

            case "J":
                aniso_param = _plot(
                    (Jp_v + Jk_v) / (4 * epsilon),
                    (Jp_h + Jk_h) / (4 * epsilon),
                    type_plot="",
                    theory=theory,
                )

            case _:
                raise ValueError(
                    f"Field {which_plot} not available. "
                    f"Available fields: {', '.join(keys)}"
                )
        if ani_param is None:
            return aniso_param

    def plot_hv_dependencies(
        self,
        tmin=None,
        tmax=None,
        vmin=0.0,
        vmax=1.2,
        which_plot="div_JK",
        overlay_vectors=False,
        ani_param=1,
        num_vectors=None,
        logscale=True,
        polar=False,
        grid=False,
        disk=0.25,
        isolines=False,
        min_iso=0.9,
        max_iso=1.1,
        r_inertial_min=None,
        r_inertial_max=None,
        epsilon=None,
        cmap="plasma",
        save=False,
        use_title=True,
    ):
        """Plot azimuthal (rho, z) dependencies of Kolmogorov law quantities.

        Parameters
        ----------
        tmin, tmax : float or None, default None
            Time window over which the fields are averaged.
        vmin, vmax : float, default 0.0 and 1.2
            Color limits of the pcolormesh.
        which_plot : str, default "div_JK"
            Field to plot: "JK", "JP", "J" or "div_JK",
            "div_JP", "div_J"
        overlay_vectors : bool, default False
            Overlay the J vector field.
        ani_param : float, default 1
            Anisotropy exponent passed to plot_Jhv_vector when overlaying.
        num_vectors : int or None, default None
            Number of arrows, passed to plot_Jhv_vector when overlaying.
        logscale : bool, default True
            Use logarithmic axes.
        polar : bool, default False
            Use log-polar axes.
        grid : bool, default False
            Show the grid on log-polar plots.
        disk : float, default 0.25
            Proportion of the log-polar disk (0.25 quarter, 0.5 half, 1 full).
        isolines : bool, default False
            Draw contour lines of the field; the 0.9-1.1 band is hatched and the compensated divergence field is returned.
        epsilon : float or None, default None
            Dissipation rate; computed from spatial means if None.
        cmap : str, default "plasma"
            Colormap of the pcolormesh.
        save : bool, default False
            Save the figure as a png.

        Returns
        -------
        ndarray
            The compensated -div(J)/(4*epsilon) field, only if isolines is
            True and which_plot is "div_JK" or "div_J".
        """
        self._raise_parallel_error("plot_hv_dependencies")

        state = self.sim.state
        keys_state_phys = state.keys_state_phys
        params = self.sim.params

        keys = ["Jl_k_hv", "divJ_k_hv"]
        if "b" in keys_state_phys:
            keys.extend(["Jl_p_hv", "divJ_p_hv"])

        to_plot, tmin, tmax = self.load_temp_average(keys, tmin, tmax)

        dimless_num = self.sim.output.spatial_means.get_dimless_numbers_averaged(
            tmin=tmin, tmax=tmax
        )["dimensional"]
        try:
            eta = dimless_num["eta"]
        except KeyError:
            warn("KeyError: 'eta' not available; eta is set to unity")
            eta = 1
        if epsilon is None:
            epsilon = dimless_num["epsK"]
            if "b" in keys_state_phys:
                epsilon += dimless_num["epsA"]

        if "b" in keys_state_phys:
            N = params.N
            title = f"$N_x={params.oper.nx}, N={N}$"
            l_O = np.sqrt(epsilon / N**3) / eta
            EKh = dimless_num["EKh"]
            u_h = np.sqrt(EKh)
            L_b = u_h / N / eta
            ani = True
        else:
            title = f"$N_x={params.oper.nx}$"
            l_O = None
            L_b = None
            ani = False

        EK = dimless_num["EKh"] + dimless_num["EKz"]
        u_rms = np.sqrt(2 * EK / 3)
        L_int = u_rms**3 / epsilon / eta
        lambda_T = u_rms * np.sqrt(15 * params.nu_2 / epsilon) / eta

        with h5py.File(self.path_file, "r") as file:
            rh_store = np.array(file["rh_store"])
            rv_store = np.array(file["rv_store"])

        RH, RV = np.meshgrid(rh_store, rv_store)

        # Compute radius for normalization
        radius = np.sqrt(RH**2 + RV**2)

        Jk_l_comp = -to_plot["Jl_k_hv"] / ((radius + 1e-14) * epsilon)
        divJk_hv = -to_plot["divJ_k_hv"] / (4 * epsilon)

        if "b" in keys_state_phys:
            Jp_l_comp = -to_plot["Jl_p_hv"] / ((radius + 1e-14) * epsilon)
            divJp_hv = -to_plot["divJ_p_hv"] / (4 * epsilon)

        def _plot(
            j_l, cmap, vmin, vmax, type_plot="K", divergence=False, polar=False
        ):
            if use_title:
                tmp_title = rf", {title}"
            else:
                tmp_title = ""
            coma = ""
            if type_plot != "":
                coma = ","
            full_title = f"$-\\mathbf{{J}}_{{{type_plot}{coma}L}}(r_h,r_v)/r\\epsilon{tmp_title}"
            save_name_file = f"J{type_plot}_L_hv"
            if divergence:
                full_title = f"$-\\nabla \\cdot \\mathbf{{J}}_{{{type_plot}}}(r_h,r_v)/4\\epsilon${tmp_title}"
                save_name_file = f"divJ{type_plot}_hv"
            axis_min = 0
            if logscale:
                axis_min = 1
            axis_max = 400
            if polar:
                save_name_file += "_polar"
                R = np.sqrt(RH[1:] ** 2 + RV[1:] ** 2) / eta
                Theta = np.arctan2(RV[1:], RH[1:])

                log_R = np.log10(R + 1e-14)

                fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
                im = ax.pcolormesh(
                    Theta, log_R, j_l, cmap=cmap, vmin=vmin, vmax=vmax
                )
                fig.colorbar(im, ax=ax)

                r_ticks = [1, 10, 100]
                ax.set_rticks([np.log10(r) for r in r_ticks])
                ax.set_yticklabels([str(r) for r in r_ticks])
                theta_mid = np.radians(90 - (360 + 40) * disk)
                r_mid = (
                    np.log10(axis_min if axis_min > 0 else 1) + np.log10(axis_max)
                ) / 2
                ax.text(
                    theta_mid,
                    r_mid,
                    r"$r/\eta$",
                    fontsize="x-large",
                    ha="center",
                    va="center",
                    rotation=0,
                )
                ax.grid(grid)
                if overlay_vectors:
                    save_name_file += "_overlay"
                    if len(which_plot) > 3:
                        _which_plot = which_plot.removeprefix("div_")
                    else:
                        _which_plot = which_plot
                    self.plot_Jhv_vector(
                        which_plot=_which_plot,
                        axes=ax,
                        num_vectors=num_vectors,
                        logscale=logscale,
                        polar=polar,
                        disk=disk,
                        ani_param=ani_param,
                    )
                self._plot_scales(
                    ax,
                    eta,
                    l_O,
                    L_int,
                    L_b,
                    lambda_T,
                    axis_min,
                    axis_max,
                    dim=2,
                    ani=ani,
                    logscale=logscale,
                    polar=polar,
                )
                if isolines:
                    save_name_file += "_isolines"
                    levels = np.arange(min_iso, max_iso, 0.1)
                    cs = ax.contour(
                        Theta,
                        log_R,
                        j_l,
                        levels=levels,
                        colors="k",
                        linewidths=0.5,
                        label="isoline",
                    )
                    ax.clabel(cs, inline=True, fontsize="small", fmt="%.1f")
                    inertial_range = (j_l >= min_iso) & (j_l <= max_iso)
                    print(f"{inertial_range=}")
                if r_inertial_min is not None and r_inertial_max is not None:
                    theta_arc = np.linspace(0, np.pi / 2, 200)
                    for i_arc, r_arc in enumerate(
                        (r_inertial_min, r_inertial_max)
                    ):
                        rh_arc = r_arc * np.cos(theta_arc)
                        rv_arc = r_arc * np.sin(theta_arc)
                        if polar:
                            x_arc = np.arctan2(rv_arc, rh_arc)
                            y_arc = np.log10(r_arc) * np.ones_like(theta_arc)
                        else:
                            x_arc, y_arc = rh_arc, rv_arc
                        ax.plot(
                            x_arc,
                            y_arc,
                            color="saddlebrown",
                            linestyle="--",
                            linewidth=1.0,
                            label="I-R" if i_arc == 0 else None,
                        )
                ax.legend()
                ax.set_thetamin(90 - 360 * disk)
                ax.set_thetamax(90)
                ax.set_rmin(np.log10(1))
                ax.set_rmax(np.log10(400))
            else:
                fig, ax = self.output.figure_axe()
                im = ax.pcolormesh(
                    RH[1:] / eta,
                    RV[1:] / eta,
                    j_l,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                )
                fig.colorbar(im, ax=ax)
                ax.set_xlabel(r"$r_h/\eta$", fontsize="x-large")
                ax.set_ylabel(r"$r_v/\eta$", fontsize="x-large")
                ax.set_aspect("equal", "box")
                if overlay_vectors:
                    if len(which_plot) > 3:
                        _which_plot = which_plot.removeprefix("div_")
                    else:
                        _which_plot = which_plot
                    self.plot_Jhv_vector(
                        which_plot=_which_plot,
                        axes=ax,
                        num_vectors=num_vectors,
                        logscale=logscale,
                        disk=disk,
                        ani_param=ani_param,
                    )
                self._plot_scales(
                    ax,
                    eta,
                    l_O,
                    L_int,
                    L_b,
                    lambda_T,
                    axis_min,
                    axis_max,
                    dim=2,
                    ani=ani,
                    logscale=logscale,
                )
                if isolines:
                    levels = np.arange(0.4, 1.21, 0.1)
                    cs = ax.contour(
                        RH[1:] / eta,
                        RV[1:] / eta,
                        j_l,
                        levels=levels,
                        colors="k",
                        linewidths=0.5,
                    )
                    ax.clabel(cs, inline=True, fontsize="small", fmt="%.1f")
                    ax.contourf(
                        RH[1:] / eta,
                        RV[1:] / eta,
                        j_l,
                        levels=[min_iso, max_iso],
                        colors="none",
                        hatches=["///"],
                    )
                if r_inertial_min is not None and r_inertial_max is not None:
                    theta_arc = np.linspace(0, np.pi / 2, 200)
                    for i_arc, r_arc in enumerate(
                        (r_inertial_min, r_inertial_max)
                    ):
                        rh_arc = r_arc * np.cos(theta_arc)
                        rv_arc = r_arc * np.sin(theta_arc)
                        if polar:
                            x_arc = np.arctan2(rv_arc, rh_arc)
                            y_arc = np.log10(r_arc) * np.ones_like(theta_arc)
                        else:
                            x_arc, y_arc = rh_arc, rv_arc
                        ax.plot(
                            x_arc,
                            y_arc,
                            color="saddlebrown",
                            linestyle="--",
                            linewidth=1.0,
                            label="I-R" if i_arc == 0 else None,
                        )
                ax.legend()
                if logscale:
                    save_name_file += "_logscale"
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                ax.set_xlim(xmin=axis_min, xmax=axis_max)
                ax.set_ylim(ymin=axis_min, ymax=axis_max)
            ax.set_title(full_title, fontsize="x-large")
            plt.tight_layout()
            if save:
                save_name_file += ".png"
                plt.savefig(save_name_file, dpi=300)
            plt.show()

        if which_plot in ("J", "div_J") and "b" not in keys_state_phys:
            which_plot = which_plot.replace("J", "JK")

        if which_plot in ("JP", "div_JP") and "b" not in keys_state_phys:
            raise ValueError(
                f"Cannot plot '{which_plot}': buoyancy field 'b' is not present. "
                f"Available fields: {', '.join(keys)}"
            )

        match which_plot:
            case "JK":
                _plot(
                    Jk_l_comp[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="K",
                    divergence=False,
                    polar=polar,
                )

            case "div_JK":
                if isolines:
                    divJ = divJk_hv[1:]
                _plot(
                    divJk_hv[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="K",
                    divergence=True,
                    polar=polar,
                )
            case "JP":
                _plot(
                    Jp_l_comp[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="P",
                    divergence=False,
                    polar=polar,
                )

            case "div_JP":
                _plot(
                    divJp_hv[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="P",
                    divergence=True,
                    polar=polar,
                )

            case "J":
                _plot(
                    Jp_l_comp[1:] + Jk_l_comp[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="",
                    divergence=False,
                    polar=polar,
                )

            case "div_J":
                if isolines:
                    divJ = divJp_hv[1:] + divJk_hv[1:]
                _plot(
                    divJp_hv[1:] + divJk_hv[1:],
                    cmap,
                    vmin,
                    vmax,
                    type_plot="",
                    divergence=True,
                    polar=polar,
                )
            case _:
                raise ValueError(
                    f"Field {which_plot} not available. "
                    f"Available fields: {', '.join(keys)}"
                )
        if isolines:
            return divJ

    def plot_alpha_map(
        self,
        tmin=None,
        tmax=None,
        which_plot="J",
        vmin=0.0,
        vmax=1.0,
        tol=0.1,
        divJ=None,
        min_iso=0.9,
        max_iso=1.1,
        r_inertial_min=None,
        r_inertial_max=None,
        logscale=True,
        polar=False,
        grid=False,
        disk=0.25,
        isolines=False,
        epsilon=None,
        cmap="plasma",
        save=False,
        use_title=True,
    ):
        """Plot the local anisotropy exponent alpha(r_h, r_v).

        At each point the exponent compatible with the theoretical field
        J ~ (-r_h, -alpha*r_v) is alpha = (J_v * r_h) / (J_h * r_v). The
        region where alpha is roughly uniform (within `tol` of the median)
        is outlined and used to average alpha.

        Parameters
        ----------
        tmin, tmax : float or None, default None
            Time window over which the fields are averaged.
        which_plot : str, default "J"
            Field to use: "JK", "JP" or "J".
        vmin, vmax : float, default 0.0 and 2.0
            Color limits of the alpha map.
        tol : float, default 0.1
            Relative half-width defining the uniform region:
            |alpha - median| <= tol * |median|.
        logscale : bool, default True
            Use logarithmic axes (non-polar).
        polar : bool, default False
            Use log-polar axes.
        grid : bool, default False
            Show the grid on log-polar plots.
        disk : float, default 0.25
            Proportion of the log-polar disk.
        isolines : bool, default False
            Draw contour lines of alpha.
        epsilon : float or None, default None
            Dissipation rate; computed from spatial means if None.
        cmap : str, default "plasma"
            Colormap of the map.
        save : bool, default False
            Save the figure as a png.

        Returns
        -------
        alpha_mean : float
            Mean of alpha over the uniform region.
        uniform_region : ndarray of bool
            Mask of the uniform region, on the (r_h, r_v) grid.
        """
        self._raise_parallel_error("plot_alpha_map")

        state = self.sim.state
        keys_state_phys = state.keys_state_phys
        params = self.sim.params

        dimless_num = self.sim.output.spatial_means.get_dimless_numbers_averaged(
            tmin=tmin, tmax=tmax
        )["dimensional"]
        try:
            eta = dimless_num["eta"]
        except KeyError:
            warn("KeyError: 'eta' not available; eta is set to unity")
            eta = 1
        if epsilon is None:
            epsilon = dimless_num["epsK"]
            if "b" in keys_state_phys:
                epsilon += dimless_num["epsA"]

        if "b" in keys_state_phys:
            N = params.N
            title = f"$N_x={params.oper.nx}, N={N}$"
            l_O = np.sqrt(epsilon / N**3) / eta
            EKh = dimless_num["EKh"]
            u_h = np.sqrt(EKh)
            L_b = u_h / N / eta
            ani = True
        else:
            title = f"$N_x={params.oper.nx}$"
            l_O = None
            L_b = None
            ani = False

        EK = dimless_num["EKh"] + dimless_num["EKz"]
        u_rms = np.sqrt(2 * EK / 3)
        L_int = u_rms**3 / epsilon / eta
        lambda_T = u_rms * np.sqrt(15 * params.nu_2 / epsilon) / eta

        keys = ["Jh_k_hv", "Jv_k_hv"]
        if "b" in keys_state_phys:
            keys.extend(["Jh_p_hv", "Jv_p_hv"])

        to_plot, _, _ = self.load_temp_average(keys, tmin, tmax)
        with h5py.File(self.path_file, "r") as file:
            rh_store = np.array(file["rh_store"])
            rv_store = np.array(file["rv_store"])

        RH, RV = np.meshgrid(rh_store, rv_store)
        RH /= eta
        RV /= eta

        if which_plot in ("J", "JP") and "b" not in keys_state_phys:
            which_plot = "JK"

        match which_plot:
            case "JK":
                j_h = to_plot["Jh_k_hv"]
                j_v = to_plot["Jv_k_hv"]
                type_plot = "_K"
            case "JP":
                j_h = to_plot["Jh_p_hv"]
                j_v = to_plot["Jv_p_hv"]
                type_plot = "_P"
            case "J":
                j_h = to_plot["Jh_k_hv"] + to_plot["Jh_p_hv"]
                j_v = to_plot["Jv_k_hv"] + to_plot["Jv_p_hv"]
                type_plot = ""
            case _:
                raise ValueError(
                    f"Field {which_plot} not available. "
                    f"Available fields: {', '.join(keys)}"
                )

        # local exponent: alpha = (J_v * r_h) / (J_h * r_v)
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha_map = (j_v * RH) / (j_h * RV)
        alpha_map = np.where(np.isfinite(alpha_map), alpha_map, np.nan)

        axis_min = 1 if logscale else 0
        axis_max = 400

        inside = (
            (RH >= axis_min)
            & (RH <= axis_max)
            & (np.abs(RV) >= axis_min)
            & (np.abs(RV) <= axis_max)
        )

        use_r_range = r_inertial_min is not None and r_inertial_max is not None
        if use_r_range:
            R_grid = np.hypot(RH, RV)
            inside &= (R_grid >= r_inertial_min) & (R_grid <= r_inertial_max)
        elif divJ is not None:
            divJ_full = np.vstack([np.zeros((1, divJ.shape[1])), divJ])
            inside &= (divJ_full >= min_iso) & (divJ_full <= max_iso)

        alpha_in = np.where(inside, alpha_map, np.nan)
        alpha_med = np.nanmedian(alpha_in)
        uniform_region = (
            np.abs(alpha_in - alpha_med) <= tol * np.abs(alpha_med)
        ) & np.isfinite(alpha_in)
        alpha_mean = np.nanmean(np.where(uniform_region, alpha_in, np.nan))
        print(f"{alpha_med=}, {alpha_mean=}, npoints={uniform_region.sum()}")

        if use_title:
            tmp_title = rf", {title}"
        else:
            tmp_title = ""
        full_title = (
            rf"$\alpha(r_h,r_v)${tmp_title}"
            rf", $\langle\alpha\rangle = {round(alpha_mean, 2)}$"
        )
        save_name_file = f"alpha{type_plot}_map"

        if polar:
            save_name_file += "_polar"
            R = np.hypot(RH[1:], RV[1:])
            Theta = np.arctan2(RV[1:], RH[1:])
            log_R = np.log10(R + 1e-14)

            fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
            im = ax.pcolormesh(
                Theta, log_R, alpha_map[1:], cmap=cmap, vmin=vmin, vmax=vmax
            )
            fig.colorbar(im, ax=ax)

            r_ticks = [1, 10, 100]
            ax.set_rticks([np.log10(r) for r in r_ticks])
            ax.set_yticklabels([str(r) for r in r_ticks])
            theta_mid = np.radians(90 - (360 + 40) * disk)
            r_mid = (
                np.log10(axis_min if axis_min > 0 else 1) + np.log10(axis_max)
            ) / 2
            ax.text(
                theta_mid,
                r_mid,
                r"$r/\eta$",
                fontsize="x-large",
                ha="center",
                va="center",
                rotation=0,
            )
            ax.grid(grid)
            self._plot_scales(
                ax,
                eta,
                l_O,
                L_int,
                L_b,
                lambda_T,
                axis_min,
                axis_max,
                dim=2,
                ani=ani,
                logscale=logscale,
                polar=polar,
            )
            ax.contour(
                Theta,
                log_R,
                uniform_region[1:].astype(float),
                levels=[0.5],
                colors="saddlebrown",
                linestyles="--",
                linewidths=1.0,
            )
            ax.plot([], [], color="saddlebrown", linestyle="--", label="uniform")
            ax.legend()
            ax.set_thetamin(90 - 360 * disk)
            ax.set_thetamax(90)
            ax.set_rmin(np.log10(1))
            ax.set_rmax(np.log10(axis_max))
        else:
            fig, ax = self.output.figure_axe()
            im = ax.pcolormesh(
                RH[1:], RV[1:], alpha_map[1:], cmap=cmap, vmin=vmin, vmax=vmax
            )
            fig.colorbar(im, ax=ax)
            ax.set_xlabel(r"$r_h/\eta$", fontsize="x-large")
            ax.set_ylabel(r"$r_v/\eta$", fontsize="x-large")
            ax.set_aspect("equal", "box")
            self._plot_scales(
                ax,
                eta,
                l_O,
                L_int,
                L_b,
                lambda_T,
                axis_min,
                axis_max,
                dim=2,
                ani=ani,
                logscale=logscale,
            )
            if isolines:
                save_name_file += "_isolines"
                cs = ax.contour(
                    RH[1:],
                    RV[1:],
                    alpha_map[1:],
                    levels=np.linspace(vmin, vmax, 9),
                    colors="k",
                    linewidths=0.5,
                )
                ax.clabel(cs, inline=True, fontsize="small", fmt="%.1f")
            ax.contour(
                RH[1:],
                RV[1:],
                uniform_region[1:].astype(float),
                levels=[0.5],
                colors="saddlebrown",
                linestyles="--",
                linewidths=1.0,
            )
            ax.plot([], [], color="saddlebrown", linestyle="--", label="uniform")
            ax.legend()
            if logscale:
                save_name_file += "_logscale"
                ax.set_xscale("log")
                ax.set_yscale("log")
            ax.set_xlim(xmin=axis_min, xmax=axis_max)
            ax.set_ylim(ymin=axis_min, ymax=axis_max)

        ax.set_title(full_title, fontsize="x-large")
        plt.tight_layout()
        if save:
            save_name_file += ".png"
            plt.savefig(save_name_file, dpi=300)
        plt.show()

        return alpha_mean, uniform_region

    def plot_JL_aniso_map(
        self,
        tmin=None,
        tmax=None,
        which_plot="J",
        which_map="diff",
        ani_param=1.0,
        vmin=None,
        vmax=None,
        compensate=True,
        logscale=True,
        polar=False,
        grid=False,
        disk=0.25,
        isolines=False,
        epsilon=None,
        cmap="plasma",
        save=False,
        use_title=True,
    ):
        """Plot J_L projected on the isotropic or anisotropic radial direction.

        The isotropic longitudinal component is the projection of J on
        (r_h, r_v)/r; the anisotropic one is the projection on
        (r_h, alpha*r_v)/sqrt(r_h**2 + alpha**2*r_v**2).

        Parameters
        ----------
        tmin, tmax : float or None, default None
            Time window over which the fields are averaged.
        which_plot : str, default "J"
            Field to use: "JK", "JP" or "J".
        which_map : {"iso", "aniso", "diff"}, default "diff"
            Quantity to plot: isotropic J_L, anisotropic J_L, or their
            difference (aniso - iso).
        ani_param : float, default 1.0
            Anisotropy exponent alpha used for the anisotropic projection.
        vmin, vmax : float or None, default None
            Color limits; symmetric around zero by default for "diff".
        compensate : bool, default True
            Divide J_L by (r * epsilon), as in plot_radial_dependencies.
        logscale : bool, default True
            Use logarithmic axes (non-polar).
        polar : bool, default False
            Use log-polar axes.
        grid : bool, default False
            Show the grid on log-polar plots.
        disk : float, default 0.25
            Proportion of the log-polar disk.
        isolines : bool, default False
            Draw contour lines of the mapped field.
        epsilon : float or None, default None
            Dissipation rate; computed from spatial means if None.
        cmap : str, default "plasma"
            Colormap of the map.
        save : bool, default False
            Save the figure as a png.

        Returns
        -------
        ndarray
            The mapped field on the (r_h, r_v) grid.
        """
        self._raise_parallel_error("plot_JL_aniso_map")

        state = self.sim.state
        keys_state_phys = state.keys_state_phys
        params = self.sim.params

        dimless_num = self.sim.output.spatial_means.get_dimless_numbers_averaged(
            tmin=tmin, tmax=tmax
        )["dimensional"]
        try:
            eta = dimless_num["eta"]
        except KeyError:
            warn("KeyError: 'eta' not available; eta is set to unity")
            eta = 1
        if epsilon is None:
            epsilon = dimless_num["epsK"]
            if "b" in keys_state_phys:
                epsilon += dimless_num["epsA"]

        if "b" in keys_state_phys:
            N = params.N
            title = f"$N_x={params.oper.nx}, N={N}$"
            l_O = np.sqrt(epsilon / N**3) / eta
            EKh = dimless_num["EKh"]
            u_h = np.sqrt(EKh)
            L_b = u_h / N / eta
            ani = True
        else:
            title = f"$N_x={params.oper.nx}$"
            l_O = None
            L_b = None
            ani = False

        EK = dimless_num["EKh"] + dimless_num["EKz"]
        u_rms = np.sqrt(2 * EK / 3)
        L_int = u_rms**3 / epsilon / eta
        lambda_T = u_rms * np.sqrt(15 * params.nu_2 / epsilon) / eta

        keys = ["Jh_k_hv", "Jv_k_hv"]
        if "b" in keys_state_phys:
            keys.extend(["Jh_p_hv", "Jv_p_hv"])

        to_plot, _, _ = self.load_temp_average(keys, tmin, tmax)
        with h5py.File(self.path_file, "r") as file:
            rh_store = np.array(file["rh_store"])
            rv_store = np.array(file["rv_store"])

        RH, RV = np.meshgrid(rh_store, rv_store)
        RH /= eta
        RV /= eta

        if which_plot in ("J", "JP") and "b" not in keys_state_phys:
            which_plot = "JK"

        match which_plot:
            case "JK":
                j_h = to_plot["Jh_k_hv"]
                j_v = to_plot["Jv_k_hv"]
                type_plot = "_K"
            case "JP":
                j_h = to_plot["Jh_p_hv"]
                j_v = to_plot["Jv_p_hv"]
                type_plot = "_P"
            case "J":
                j_h = to_plot["Jh_k_hv"] + to_plot["Jh_p_hv"]
                j_v = to_plot["Jv_k_hv"] + to_plot["Jv_p_hv"]
                type_plot = ""
            case _:
                raise ValueError(
                    f"Field {which_plot} not available. "
                    f"Available fields: {', '.join(keys)}"
                )

        alpha = ani_param
        r_iso_eta = np.hypot(RH, RV)
        r_ani_eta = np.sqrt(RH**2 + (alpha * RV) ** 2)

        with np.errstate(divide="ignore", invalid="ignore"):
            JL_iso = (j_h * RH + j_v * RV) / r_iso_eta
            JL_ani = (j_h * RH + alpha * j_v * RV) / r_ani_eta
            if compensate:
                JL_iso = -JL_iso / (r_iso_eta * eta * epsilon)
                JL_ani = -JL_ani / (r_ani_eta * eta * epsilon)

        sub = type_plot.lstrip("_")
        coma = "," if sub else ""

        match which_map:
            case "iso":
                field = JL_iso
                label = rf"$-J_{{{sub}{coma}L}}$"
                save_name_file = f"JL{type_plot}_iso_map"
            case "aniso":
                field = JL_ani
                label = rf"$-J_{{{sub}{coma}L,aniso}}$"
                save_name_file = f"JL{type_plot}_aniso_map"
            case "diff":
                field = JL_ani - JL_iso
                label = rf"$-\left(J_{{{sub}{coma}L,aniso}} - J_{{{sub}{coma}L}}\right)$"
                save_name_file = f"JL{type_plot}_diff_map"
            case _:
                raise ValueError(
                    f"which_map {which_map} not available. "
                    'Available: "iso", "aniso", "diff".'
                )
        field = np.where(np.isfinite(field), field, np.nan)

        if which_map == "diff" and vmin is None and vmax is None:
            vlim = np.nanpercentile(np.abs(field), 98)
            vmin, vmax = -vlim, vlim
            if cmap == "plasma":
                cmap = "RdBu_r"

        if use_title:
            tmp_title = rf", {title}"
        else:
            tmp_title = ""
        full_title = f"{label}$(r_h,r_v)${tmp_title}"
        if alpha != 1:
            full_title += rf", $\alpha = {round(alpha, 2)}$"
        if compensate:
            full_title = full_title.replace(
                "$(r_h,r_v)$", r"$(r_h,r_v)/r\epsilon$"
            )

        axis_min = 1 if logscale else 0
        axis_max = 400

        if polar:
            save_name_file += "_polar"
            R = np.hypot(RH[1:], RV[1:])
            Theta = np.arctan2(RV[1:], RH[1:])
            log_R = np.log10(R + 1e-14)

            fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
            im = ax.pcolormesh(
                Theta, log_R, field[1:], cmap=cmap, vmin=vmin, vmax=vmax
            )
            fig.colorbar(im, ax=ax)

            r_ticks = [1, 10, 100]
            ax.set_rticks([np.log10(r) for r in r_ticks])
            ax.set_yticklabels([str(r) for r in r_ticks])
            theta_mid = np.radians(90 - (360 + 40) * disk)
            r_mid = (
                np.log10(axis_min if axis_min > 0 else 1) + np.log10(axis_max)
            ) / 2
            ax.text(
                theta_mid,
                r_mid,
                r"$r/\eta$",
                fontsize="x-large",
                ha="center",
                va="center",
                rotation=0,
            )
            ax.grid(grid)
            self._plot_scales(
                ax,
                eta,
                l_O,
                L_int,
                L_b,
                lambda_T,
                axis_min,
                axis_max,
                dim=2,
                ani=ani,
                logscale=logscale,
                polar=polar,
            )
            ax.legend()
            ax.set_thetamin(90 - 360 * disk)
            ax.set_thetamax(90)
            ax.set_rmin(np.log10(1))
            ax.set_rmax(np.log10(axis_max))
        else:
            fig, ax = self.output.figure_axe()
            im = ax.pcolormesh(
                RH[1:], RV[1:], field[1:], cmap=cmap, vmin=vmin, vmax=vmax
            )
            fig.colorbar(im, ax=ax)
            ax.set_xlabel(r"$r_h/\eta$", fontsize="x-large")
            ax.set_ylabel(r"$r_v/\eta$", fontsize="x-large")
            ax.set_aspect("equal", "box")
            self._plot_scales(
                ax,
                eta,
                l_O,
                L_int,
                L_b,
                lambda_T,
                axis_min,
                axis_max,
                dim=2,
                ani=ani,
                logscale=logscale,
            )
            if isolines:
                save_name_file += "_isolines"
                cs = ax.contour(
                    RH[1:],
                    RV[1:],
                    field[1:],
                    levels=8,
                    colors="k",
                    linewidths=0.5,
                )
                ax.clabel(cs, inline=True, fontsize="small", fmt="%.2f")
            ax.legend()
            if logscale:
                save_name_file += "_logscale"
                ax.set_xscale("log")
                ax.set_yscale("log")
            ax.set_xlim(xmin=axis_min, xmax=axis_max)
            ax.set_ylim(ymin=axis_min, ymax=axis_max)

        ax.set_title(full_title, fontsize="x-large")
        plt.tight_layout()
        if save:
            save_name_file += ".png"
            plt.savefig(save_name_file, dpi=300)
        plt.show()

        return field
