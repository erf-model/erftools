# ERF plotfiles over terrain

What ERF writes for a run over terrain or on a stretched vertical grid, and how to read it so that a plot's vertical axis is
physical height rather than the index `k`. The notebook runs on a small ERF run that the command below makes; the run's output is
not in the repository.

<!-- links checked 2026-12-10: each answered 200 with the page named here -->

## What ERF writes, and what a generic AMReX reader assumes

ERF writes AMReX plotfiles ([Plotfiles](https://erf.readthedocs.io/en/latest/Plotfiles.html); the viewers are on its
[Visualization](https://erf.readthedocs.io/en/latest/Visualization.html) page). A plotfile's Header describes a **uniform**
Cartesian grid: `dz` is the domain height divided by the number of cells, with no terrain. That is what AMReX's own tools and
most readers assume, and it places every cell at `k * dz`.

With terrain or a stretched grid (`erf.terrain_type`, `erf.initial_dz` with `erf.grid_stretching_ratio`, or
`erf.terrain_z_levels`), ERF writes the real heights in two places:
- **`z_phys`**, a cell variable when it is in `erf.plot_vars_1`: each cell centre's height above sea level.
- **`Nu_nd`**, a nodal MultiFab written beside the cell data (`Level_0/Nu_nd_H`, `Nu_nd_D_*`). Its components, named in the
  Header after the cell variables, are `amrexvec_nu_x`, `amrexvec_nu_y` and `amrexvec_nu_z`: each node's displacement from the
  uniform grid. `nu_x` and `nu_y` are 0. `nu_z` is the node's height minus `k * dz`, so a node's height is `k * dz` plus
  `nu_z` (ERF's `WriteMultiLevelPlotfileWithTerrain`, `Source/IO/ERF_Plotfile.cpp`). Nothing is added for the domain's bottom:
  the heights already include `geometry.prob_lo`, as a run with the bottom at 100 m shows.

ERF's 2-D plotfiles (`erf.plot2d_vars_1`) have one cell in z and no `Nu_nd`; their terrain is the variable `z_surf`.

What follows from the geometry, and what the notebook shows:
- **Physical height.** Rebuild the node heights from `nu_z`, or use `z_phys`; the two agree.
- **Stretching.** The cell thickness changes with `k`, and only `z_phys` or `Nu_nd` show it.
- **Constant `k` against constant height.** Over terrain a level of constant `k` follows the ground. A map at one height needs
  interpolation along each column, and has no value where the column does not reach it, including below the first cell centre.
- **Above sea level against above ground.** `z_phys` is above sea level; above ground subtracts the surface height.

## Readers

| Reader | Cell variables | `Nu_nd` | Vertical coordinate |
|---|---|---|---|
| [pyAMReX](https://pyamrex.readthedocs.io/) (`amrex.space3d`) | `PlotFileData.get` | `VisMF.Read('<plotfile>/Level_0/Nu_nd')` | none given; build it |
| [xamrex](https://github.com/hetland/xamrex) (xarray backend, `engine='amrex'`) | yes | yes, as `amrexvec_nu_*` on node dimensions | the Header's uniform `z` |
| [yt](https://yt-project.org/) (erftools' `Plotfile` reads through it) | yes, `z_phys` included | not read | the Header's uniform `z` |
| [AMReXplorer](https://github.com/AMReX-Codes/amrexplorer) | desktop viewer; its Python package reads values only | the viewer draws the terrain-following grid | not used in the notebook |

xamr ([hetland/xamr](https://github.com/hetland/xamr)) is deprecated by its author in favour of xamrex. None of these readers
puts cells at physical height by itself; erftools' functions below do that from the arrays any of them gives.

## Files in this directory
<!-- the list below is checked by tests/notebooks/test_erf_plotfile_geometry.py: every file it names exists, and every file is in it -->
- `erf_plotfile_geometry.ipynb`: the notebook. It reads the run with whichever of pyAMReX, xamrex and yt are installed (at least
  pyAMReX or xamrex, for `Nu_nd`), checks the rebuilt heights against `z_phys`, and plots:
  - the levels as the Header describes them against the levels ERF ran, and the cell thickness by `k`;
  - a vertical section by index and at physical height;
  - maps at constant `k`, at a constant height above sea level and at a constant height above ground;
  - the `amrexvec_nu_z` displacement at the surface and up a column;
  - the eddy viscosity and diffusivity (`nut`, `Kmv`, `Khv`), the moisture fields, and the 2-D surface diagnostics.

The geometry functions are in `erftools.postprocessing.plotting`: `node_heights`, `cell_heights`, `layer_thickness`,
`at_height` and `terrain_section`. They take numpy arrays indexed (x, y, z), as AMReX's own arrays are.

## The sample

ERF's regression deck `Exec/RegTests/AnelasticScalarAdvection/inputs_hill`, unchanged, is the smallest one with both terrain and
a stretched grid: a 100 m hill on a 32 x 32 x 12 grid, cells 20 m thick at the ground growing by 1.2 per level, 30 steps. The
additions on the command line turn on what the deck alone does not write. They are ours, not the regression test's:
- `erf.moisture_model=Kessler`: the moisture fields `qv`, `qc`, `qrain`. This problem starts with no water vapour, so they stay 0.
- `erf.les_type=Smagorinsky` with `erf.Cs=0.1`: the eddy viscosity and diffusivity `nut`, `Kmv`, `Khv`.
- `zlo.type=surface_layer` with `erf.most.z0=0.1`: the surface diagnostics.
- `erf.plot_vars_1`, `erf.plot2d_file_1`, `erf.plot2d_int_1` and `erf.plot2d_vars_1`: which 3-D and 2-D fields are written.

## Run it

From this directory, with an ERF build (ERF 837f10c0 was used here):

```bash
# ERF_HOME: an ERF checkout (here beside this directory; set it otherwise). ERF_EXEC: its executable. A GNU make build in
# ERF_HOME/Exec names it ERF3d.gnu.<options>.ex; a CMake build calls it erf_exec.
ERF_HOME=${ERF_HOME:-$(pwd)/../ERF}
ERF_EXEC=${ERF_EXEC:-$(ls ${ERF_HOME}/Exec/ERF3d.*.ex | head -n 1)}
mkdir -p hill_run && cd hill_run
mpiexec -n 2 ${ERF_EXEC} ${ERF_HOME}/Exec/RegTests/AnelasticScalarAdvection/inputs_hill \
    max_step=30 erf.plot_int_1=30 \
    erf.moisture_model=Kessler \
    erf.les_type=Smagorinsky erf.Cs=0.1 \
    zlo.type=surface_layer erf.most.z0=0.1 \
    erf.plot_vars_1="density theta qv qc qrain x_velocity y_velocity z_velocity z_phys nut Kmv Khv" \
    erf.plot2d_file_1=plt2d erf.plot2d_int_1=30 \
    erf.plot2d_vars_1="z_surf u_star t_surf u_10m v_10m precip_total_accum"
```

It takes a few seconds and writes `hill_run/plt00030` and `hill_run/plt2d00030` (about 2 MB). Then open the notebook here, or set
`ERF_HILL_RUN` to a directory that already holds those two plotfiles. Install the readers you want: pyAMReX (for example from
conda-forge), xamrex from its repository, yt with `pip install yt`.
