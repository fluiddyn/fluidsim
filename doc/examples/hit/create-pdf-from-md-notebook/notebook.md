---
authors: ["Clovis Lambert", "Pierre Augier"]
abstract: |
  A executable notebook to analyse a simulation
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
exports:
  - format: typst
    template: lapreprint-typst
execute:
  depends_on_env: ["PATH_SIMUL_DIR"]

---

Here is a notebook containing the main output necessary to analyse a simulation.

# Description of a simulation

First, lets describe which simulation we analyse.

## Import module and loading paths

Here are the important modules for the following:

```{code-cell}
import os, shutil
import numpy as np
import sys
import h5py
import matplotlib.pyplot as plt
from pathlib import Path

from fluidsim import load
```

Here we load the simulation with the corresponding simulation path:

```{code-cell} ipython3
simu_path = Path(os.environ.get("PATH_SIMUL_DIR", None))
print(f"{simu_path = }")
sim = load(simu_path, hide_stdout=True)

graph_path = Path("/home/users/lambert7cl/25lambert/book/presentations/seminaire_LEGI/images_kolmo_law")
SAVE = False
```


## Dimensionless number

In this section we list the important dimensionless numbers in two ways: from input and output values.

### Quantities calculated from input values

```{code-cell} ipython3
from math import pi

try:
  N = sim.params.N
except AttributeError:
  N = None

nz = sim.params.oper.nz
nx = nz
Lx = sim.params.oper.Lx
Lz = sim.params.oper.Lz
delta_kz = 2 * np.pi / Lz

k_max = delta_kz * nz / 2
nu = sim.params.nu_2
eta_input = nu ** (3/4)
kmaxeta = k_max * eta_input

Re = 1 / nu

strat = False
if N is not None:
  Fh = 1 / (N) # injection_rate**1/3 / (Lfh**2/3 * N)
  Rb = Re * (Fh**2)
  strat = True
else:
  Fh = None
  Rb = None

print(f"{kmaxeta=}")
print(f"{Fh=}")
print(f"R{Re=}")
print(f"{Rb=}")
print(f"{nu=}")
```

Select the min and max values depending on the simulation.

```{code-cell} ipython3
if N is None:
  if nz == 640:
    tmin = 66.6
  else:
    tmin = 60.2
else:
  if N == 10:
    if nz == 640:
      if "18-09-46" in simu_path.name:
        tmin = 11
      elif "2026-11-23" in simu_path.name:
        tmin = 15.2
      else:
        tmin = 11.5
    elif nz == 1024:
      tmin = 14
  elif N == 2:
    tmin = 9
  elif N == 25:
    if nz == 1024:
      tmin = 11.5
    else:
      tmin = 18.266
  elif N == 15:
    if nz == 1024:
      tmin = 22
    else:
      tmin = 25
  elif N == 20:
    # tmin = 17.4
    tmin = 20
  elif N == 0.1:
    tmin = 26
  elif N == 1:
    tmin = 21
  elif N == 4:
    tmin = 22
tmax = None


print(f"{tmin=}")
print(f"{tmax=}")
```

### Quantities calculated from output values

```{code-cell} ipython3
sim.output.spatial_means.plot_dimless_numbers_versus_time()
```

```{code-cell} ipython3
dimless_numbers = sim.output.spatial_means.get_dimless_numbers_averaged(tmin=tmin, tmax=tmax)
dimless_numbers
```

Title for figures:

```{code-cell} ipython3
kmax_eta_measured = np.round(dimless_numbers['k_max*eta'],1)
title_simul = fr"$N_x = {nx}$, $k_{{max}} \eta = {kmax_eta_measured}$"
if N is not None:
  title_simul += fr", $N = {N}$"
```

```{code-cell} ipython3
all_numbers = sim.output.get_mean_values(tmin=tmin, tmax=tmax)
all_numbers

EKh = all_numbers["EKh"]
EKz = all_numbers["EKz"]
EK = EKh + EKz
U = np.sqrt(2 * EK / 3)
nu_2 = sim.params.nu_2
epsK = all_numbers["epsK"]
L_lambda = U * np.sqrt(15 * nu_2 / epsK)
Re_lambda = U * L_lambda / nu_2

L_lambda
Re_lambda
```

## Physical quantities

Here, we compute usefull quantities in the physical space.

### Velocity fields

Longitudinal velocity component $v_x$ on a horizontal cut at $z = 0$: 

```{code-cell} ipython3
if nz != 1920:
  fig, ax = sim.output.figure_axe()
  sim.output.phys_fields.plot(QUIVER=False, numfig=fig.number, type_plot="pcolor",equation="z=0")
# if SAVE:
#   filename = graph_path / f"phys_field_z=0_{N}_{nx}.png"
#   fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```

Longitudinal velocity component $v_x$ on a vertical cut at $y = 0$: 

```{code-cell} ipython3
if nz != 1920:
  fig, ax = sim.output.figure_axe()
  sim.output.phys_fields.plot(equation="y=0", vmin=-5, vmax=5, QUIVER=False, numfig=fig.number, type_plot="pcolor")
  ax = fig.axes[0]
  actual_title = ax.get_title()
  first_row = actual_title.split('\n')[0]
  ax.set_title(f"{first_row}\n" + title_simul)
  if SAVE:
    filename = graph_path / f"phys_field_y=0_{N}_{nx}.png"
    fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```

vertical velocity component $v_z$ on a horizontal cut at $z = 0$: 

```{code-cell} ipython3
if nz != 1920:
  fig, ax = sim.output.figure_axe()
  sim.output.phys_fields.plot(field="vz", QUIVER=False, numfig=fig.number, type_plot="pcolor",equation="z=0")
# filename = graph_path / f"phys_field_z=0_{N}_{nx}.png"
# fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```

Longitudinal velocity component $v_z$ on a vertical cut at $y = 0$: 

```{code-cell} ipython3
if nz != 1920:
  fig, ax = sim.output.figure_axe()
  sim.output.phys_fields.plot(field="vz", equation="y=0", QUIVER=False, numfig=fig.number, type_plot="pcolor")
# filename = graph_path / f"phys_field_y=0_{N}_{nx}.png"
# fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```

### Buoyancy field

Buoyancy $b$ on a horizontal cut at $z = 0$: 

```{code-cell} ipython3
if nz != 1920:
  if N is not None:
    fig, ax = sim.output.figure_axe()
    sim.output.phys_fields.plot(field="b", QUIVER=False, numfig=fig.number, type_plot="pcolor",equation="z=0")
  # filename = graph_path / f"phys_field_z=0_{N}_{nx}.png"
  # fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```

Buoyancy $b$ on a vertical cut at $y = 0$: 

```{code-cell} ipython3
if nz != 1920:
  if N is not None:
    fig, ax = sim.output.figure_axe()
    sim.output.phys_fields.plot(field="b", equation="y=0", QUIVER=False, numfig=fig.number, type_plot="pcolor")
  # if SAVE:
  #   filename = graph_path / f"phys_field_y=0_{N}_{nx}.png"
  #   fig.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)
```


### Energy

Total energy in the domain and energy dissipation as functions of time: 

```{code-cell} ipython3
sim.output.spatial_means.plot()
fig_nums = plt.get_fignums()
fig_energy = plt.figure(fig_nums[-2])
fig_dissipation = plt.figure(fig_nums[-1])

if SAVE:
  fig_energy.axes[0].set_title(title_simul)
  fig_energy.savefig(graph_path / f"energy_{N}_{nx}.pdf", dpi=300, bbox_inches='tight')
  fig_dissipation.axes[0].set_title(title_simul)
  fig_dissipation.savefig(graph_path / f"diss_{N}_{nx}.pdf", dpi=300, bbox_inches='tight')
```

## Spectral quantities

Here, we compute usefull quantities in the spectral space.

### Transfert and cumulated dissipation

Nonlinear turbulent energy transfer and cumulated energy spectra:  

```{code-cell} ipython3
sim.output.spect_energy_budg.plot_fluxes(tmin=tmin, tmax=tmax)
if SAVE:
  fig_nums = plt.get_fignums()
  fig_pi = plt.figure(fig_nums[-1])
  fig_pi.axes[0].set_title(title_simul)
  fig_pi.savefig(graph_path / f"Pi_{N}_{nx}.pdf", dpi=300, bbox_inches='tight')
```
### Energy spectra

One dimensional energy spectra. If the simulation is stratified, one of the spectra is horizontal and the other is vertical.

```{code-cell} ipython3
if N is not None:
    directions="hz"
else:
    directions=None
if nx==640:
  limits = (1e-2, 4)
else:
  limits = (5e-3, 4)
sim.output.spectra.plot1d(tmin=tmin, tmax=tmax, directions=directions, coef_compensate=5/3, coef_plot_k2=5, plot_length_scales=True, coef_plot_k3=300, ylim=limits)
if SAVE:
  fig_nums = plt.get_fignums()
  fig_spectra = plt.figure(fig_nums[-1])
  fig_spectra.axes[0].set_title(title_simul)
  filename = graph_path / f"spectra_1d_{N}_{nx}.pdf"
  fig_spectra.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)


```

## Structure functions

Here, we compute usefull high order statistical quantities.

### Radial dependency

First, we longitudinal radial scalar function $\langle \mathbf{J}\cdot\mathbf{r}/r \rangle_{\theta,\phi}(r)$ normalized by $-\epsilon r$ to compare with the $4/3$-rd law. Note that in the case of a stratified fluid, this quantity has a kinetic and a potential components:

```{code-cell} ipython3
sim.output.kolmo_law.plot_radial_dependencies(tmin=tmin, tmax=tmax, which_plot='J', save=SAVE)
```
### Cylindrical depency

Now, we take a look at $\nabla \cdot \mathbf{J} (r_h, r_v)$ normalized by $-4\epsilon$ which is what it is supposed to bet in the inertial range.

In log-log scale:
```{code-cell} ipython3
sim.output.kolmo_law.plot_hv_dependencies(tmin=tmin, tmax=tmax, vmax=1.2, which_plot="div_J", save=SAVE)
```

In linear scale:
```{code-cell} ipython3
sim.output.kolmo_law.plot_hv_dependencies(tmin=tmin, tmax=tmax, vmax=1.2, logscale=False, which_plot="div_J")
```

In log-polar with isolines:
```{code-cell} ipython3
divJ = sim.output.kolmo_law.plot_hv_dependencies(tmin=tmin, tmax=tmax, disk=0.25, which_plot="div_J", polar=True, isolines=True, save=SAVE)
```

### Vectorial plots

Here, we directly take a look at the vectorial field $\mathbf{J} (r_h, r_v)$ normalized by $-4\epsilon \| \mathbf{J_{th}} \-$, with $\mathbf{J_{th}} = \frac{1}{\alpha + 2}(r_h\mathbf{e_h} + \alpha r_v\mathbf{e_v})$ and $\alpha = 1$ and rescale $r_v$ with $\alpha r_v$:


```{code-cell} ipython3
sim.output.kolmo_law.plot_Jhv_vector(tmin=tmin, tmax=tmax, num_vectors=12, which_plot='J', divJ=divJ, ani_param=1, rescale_vaxis=True, save=SAVE)
```

Then we do not fix $\alpha$ and compute it inside the inertial range by the least square method:

```{code-cell} ipython3
aniso_param = sim.output.kolmo_law.plot_Jhv_vector(tmin=tmin, tmax=tmax, num_vectors=12, which_plot="J", theory=False, ani_param=None, rescale_vaxis=True, divJ=divJ, normalization="vec", polar=False, save=False)
```
In log-polar

```{code-cell} ipython3
sim.output.kolmo_law.plot_Jhv_vector(tmin=tmin, tmax=tmax, num_vectors=14, which_plot="J", theory=False, ani_param=aniso_param, rescale_vaxis=True, divJ=divJ, polar=True, save=False)
```

Comparison of streamlines

```{code-cell} ipython3
sim.output.kolmo_law.plot_Jhv_vector(tmin=tmin, tmax=tmax, num_vectors=False, which_plot="J", theory=True, ani_param=aniso_param)
```

Save files:

```{code-cell} ipython3
if SAVE:
  src_dir = Path.cwd()
  for png in src_dir.glob("*.png"):
      dest = graph_path / f"{png.stem}_{N}_{nx}.png"
      shutil.copy(png, dest)
      print(f"{png.name} -> {dest.name}")
```