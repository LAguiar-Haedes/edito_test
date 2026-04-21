from pathlib import Path
from io import BytesIO
import matplotlib.pyplot as plt
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
import xarray as xr
import matplotlib
matplotlib.use("Agg")

app = FastAPI(title="EDTO xarray test service")

DATA_FILE = Path(__file__).parent / \
    "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m_1776436427939.nc"


def open_ds():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing NetCDF file: {DATA_FILE}")
    return xr.open_dataset(DATA_FILE)


@app.get("/health")
def health():
    return {"status": "ok", "data_file": str(DATA_FILE), "exists": DATA_FILE.exists()}


@app.get("/summary")
def summary():
    try:
        ds = open_ds()
        series = ds.uo.isel(depth=0).mean(dim=["longitude", "latitude"])
        point = ds.uo.isel(latitude=0, longitude=0, depth=0)

        return {
            "dims": {k: int(v) for k, v in ds.sizes.items()},
            "uo_dtype": str(ds.uo.dtype),
            "point_first_values": point.values[:10].tolist() if point.ndim > 0 else [float(point.values)],
            "mean_surface_first_values": series.values[:10].tolist() if series.ndim > 0 else [float(series.values)],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/plot.png")
def plot_png():
    try:
        ds = open_ds()
        series = ds.uo.isel(depth=0).mean(dim=["longitude", "latitude"])

        fig, ax = plt.subplots(figsize=(10, 4))
        series.plot(ax=ax)
        ax.set_title("Mean surface uo over lon/lat")

        buf = BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)

        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
