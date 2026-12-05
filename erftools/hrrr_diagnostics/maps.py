"""Map images of 2-D fields, and GIF animations of a sequence of them."""
import math
from pathlib import Path

import numpy as np

from .inputs import proj4_parameters


def plot_map(data, x, y, proj4, title, label, output_file):
    """A filled-contour map of data on the projected grid x, y [m] of proj4, with state
    lines, coastlines and borders, written to output_file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    p = proj4_parameters(proj4)
    lcc = ccrs.LambertConformal(central_longitude=p["lon_0"], central_latitude=p["lat_0"],
                                standard_parallels=(p["lat_1"], p["lat_2"]))

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={"projection": lcc})
    ax.set_extent([x.min(), x.max(), y.min(), y.max()], crs=lcc)

    # Levels that are strictly increasing even for an all-NaN or a uniform field
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    if np.isnan(vmin) or np.isnan(vmax):
        vmin, vmax = 0.0, 1.0
    elif vmin == vmax:
        vmin, vmax = vmin - 0.1, vmax + 0.1
    levels = np.linspace(vmin, vmax, 15)

    cf = ax.contourf(x, y, data, levels=levels, cmap="turbo", extend="both", transform=lcc)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5)

    cbar = fig.colorbar(cf, ax=ax, shrink=0.8)
    cbar.set_label(label, fontsize=10, labelpad=10)
    ax.set_title(title, fontsize=12)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_gifs(base_dir, comm=None, frame_ms=200):
    """One GIF per subfolder of base_dir, of its PNG images in name order, written to
    base_dir/gifs.  With an MPI communicator the folders are shared among the ranks."""
    from PIL import Image

    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    base_dir = Path(base_dir)
    out_dir = base_dir / "gifs"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if comm is not None:
        comm.Barrier()

    folders = sorted(f for f in base_dir.iterdir() if f.is_dir() and f.name != "gifs")
    count = math.ceil(len(folders) / size) if folders else 0
    for folder in folders[rank * count:(rank + 1) * count]:
        pngs = sorted(folder.glob("*.png"))
        if not pngs:
            continue
        # RGB, no frame optimization, and each frame cleared first: no ghosting between frames
        frames = [Image.open(p).convert("RGB") for p in pngs]
        gif = out_dir / f"{folder.name}.gif"
        frames[0].save(gif, format="GIF", append_images=frames[1:], save_all=True,
                       duration=frame_ms, loop=0, optimize=False, disposal=2)
        print(f"[{rank}] {gif} ({len(frames)} frames)", flush=True)

    if comm is not None:
        comm.Barrier()
