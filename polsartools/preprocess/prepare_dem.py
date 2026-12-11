
#%%
import os
import requests
import gzip
import shutil
import zipfile
import numpy as np
from osgeo import gdal
from tqdm import tqdm
gdal.UseExceptions()

from polsartools.utils.utils import time_it


# === DEM Metadata Dictionary ===
DEM_SOURCES = {
    "SRTM1": {
        "url_template": "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{prefix}/{name}.hgt.gz",
        "ext": ".hgt.gz",
        "extract": "gzip",
    },
    "COP30": {
        "url_template": (
            "https://copernicus-dem-30m.s3.amazonaws.com/"
            "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
            "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
        ),
        "ext": ".tif",
        "extract": "direct",
    },
    "COP90": {
        "url_template": (
            "https://copernicus-dem-90m.s3.amazonaws.com/"
            "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
            "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
        ),
        "ext": ".tif",
        "extract": "direct",
    },
    "SRTM3": {
        "url_template": "https://srtm.csi.cgiar.org/wp-content/uploads/files/srtm_5x5/TIFF/{name}.zip",
        "ext": ".zip",
        "extract": "zip",
    },

    "AW3D30": {
        "ext": ".tif",
        "extract": "vsis3",
    },

    "FABDEM": {
        "url_template": (
            "https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/"
            "{folder}/{name}_FABDEM_V1-2.tif"
        ),
        "ext": ".tif",
        "extract": "direct",
    },
}

def tile_name(lat, lon):
    ns = 'N' if lat >= 0 else 'S'
    ew = 'E' if lon >= 0 else 'W'
    return f"{ns}{abs(int(lat)):02d}{ew}{abs(int(lon)):03d}"

def cgiar_tile_name(lat, lon):
    
    lat = lat+5 #right bottom indexing 
    # print(lat,lon)
    
    lat_base = (lat // 5) * 5
    lon_base = (lon // 5) * 5
    lat_index = int((60 - lat_base) // 5) + 1  # Top-down indexing
    lon_index = int((lon_base + 180) // 5) + 1  # Left-right indexing
    return f"srtm_{lon_index:02d}_{lat_index:02d}"

def fabdem_folder(lat, lon):
    lat_min = (lat // 10) * 10
    lat_max = lat_min + 10
    lon_min = (lon // 10) * 10
    lon_max = lon_min + 10

    def fmt_lat(v):
        return f"{'N' if v >= 0 else 'S'}{abs(int(v)):02d}"

    def fmt_lon(v):
        return f"{'E' if v >= 0 else 'W'}{abs(int(v)):03d}"

    return f"{fmt_lat(lat_min)}{fmt_lon(lon_min)}-{fmt_lat(lat_max)}{fmt_lon(lon_max)}_FABDEM_V1-2"
def download_tile(name, hgt_dir, dem_type="SRTM1"):
    meta = DEM_SOURCES.get(dem_type)
    if not meta:
        raise ValueError(f"Unsupported DEM type: {dem_type}")

    hgt_path = os.path.join(hgt_dir, f"{name}.hgt")
    tif_path = os.path.join(hgt_dir, f"{name}.tif")

    # === ALOS World 3D 30m (AW3D30) via OpenTopography public S3 VRT ===
    if dem_type == "AW3D30":
        if os.path.exists(tif_path):
            return tif_path

        lat = int(name[1:3]) * (1 if name[0] == "N" else -1)
        lon = int(name[4:7]) * (1 if name[3] == "E" else -1)
        tile_bounds = (lon, lat, lon + 1, lat + 1)

        gdal.SetConfigOption("AWS_S3_ENDPOINT", "opentopography.s3.sdsc.edu")
        gdal.SetConfigOption("AWS_NO_SIGN_REQUEST", "YES")

        try:
            gdal.Warp(
                tif_path,
                "/vsis3/raster/AW3D30/AW3D30_global.vrt",
                outputBounds=tile_bounds,
                format="GTiff",
                creationOptions=["COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"],
            )
            if os.path.exists(tif_path):
                return tif_path
            return None
        except Exception as e:
            if os.path.exists(tif_path):
                os.remove(tif_path)
            print(f"Error fetching AW3D30 tile {name}: {e}")
            return None

    # === Copernicus DEMs ===
    if dem_type.startswith("COP"):
        if os.path.exists(tif_path):
            return tif_path

        ns = name[0]
        lat = int(name[1:3])
        ew = name[3]
        lon = int(name[4:7])
        url = meta["url_template"].format(ns=ns, lat=lat, ew=ew, lon=lon)

        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                with open(tif_path, "wb") as f:
                    f.write(r.content)
                return tif_path
            else:
                print(f"Copernicus tile not found: {name} (HTTP {r.status_code})")
                return None
        except Exception as e:
            print(f"Error downloading Copernicus tile {name}: {e}")
            return None

    # === CGIAR SRTM90 ===
    if dem_type == "SRTM3":
        url = meta["url_template"].format(name=name)
        archive_path = os.path.join(hgt_dir, f"{name}.zip")

        for file in os.listdir(hgt_dir):
            if file.startswith(name) and file.endswith(".tif"):
                return os.path.join(hgt_dir, file)

        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                with open(archive_path, "wb") as f:
                    f.write(r.content)
                with zipfile.ZipFile(archive_path, "r") as zip_ref:
                    zip_ref.extractall(hgt_dir)
                os.remove(archive_path)
                for file in os.listdir(hgt_dir):
                    if file.startswith(name) and file.endswith(".tif"):
                        return os.path.join(hgt_dir, file)
                print(f"No .tif file found after extracting {name}")
                return None
            else:
                print(f"CGIAR tile not found: {name}")
                return None
        except Exception as e:
            print(f"Error downloading CGIAR tile {name}: {e}")
            return None

    # === FABDEM ===
    if dem_type == "FABDEM":
        if os.path.exists(tif_path):
            return tif_path

        lat = int(name[1:3]) * (1 if name[0] == "N" else -1)
        lon = int(name[4:7]) * (1 if name[3] == "E" else -1)
        folder = fabdem_folder(lat, lon)
        url = meta["url_template"].format(folder=folder, name=name)

        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                with open(tif_path, "wb") as f:
                    f.write(r.content)
                return tif_path
            print(f"FABDEM tile not found: {name} (HTTP {r.status_code})")
            return None
        except Exception as e:
            print(f"Error downloading FABDEM tile {name}: {e}")
            return None

    # === SRTM1 ===
    prefix = name[:3]
    url = meta["url_template"].format(prefix=prefix, name=name)
    archive_path = os.path.join(hgt_dir, f"{name}{meta['ext']}")

    if os.path.exists(hgt_path):
        return hgt_path

    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            with open(archive_path, "wb") as f:
                f.write(r.content)
            if meta["extract"] == "gzip":
                with gzip.open(archive_path, "rb") as f_in, open(hgt_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            os.remove(archive_path)
            return hgt_path
        else:
            print(f"Tile not found: {name}")
            return None
    except Exception as e:
        print(f"Error downloading {name}: {e}")
        return None

def create_empty_hgt(path):
    empty_data = np.full((3601, 3601), -32768, dtype=np.int16)
    with open(path, 'wb') as f:
        f.write(empty_data.tobytes())
    print(f"Created empty HGT tile: {os.path.basename(path)}")
@time_it
def prepare_dem(bbox,out_path="dem.tif", 
                dem_type="SRTM1",
                hgt_dir="hgt_tiles",  
                apply_correction=True,                 
                clip=True,
                clean_tiles=True
                ):
    
    """
    Prepares a Digital Elevation Model (DEM) from downloaded elevation tiles.

    This function downloads elevation tiles based on a bounding box, mosaics them into a single raster,
    optionally applies ellipsoid height correction, clips to the bounding box, and saves the result as a GeoTIFF.
    Temporary tile files can be cleaned up after processing.
    
    Examples
    --------
    >>> bbox = (-70.2, 43.5, -66.2, 45.8)  # xmin, ymin, xmax, ymax
    >>> prepare_dem(bbox, out_path="SRTM1_mosaic_clip.tif")
    >>> prepare_dem(bbox, out_path="SRTM3_mosaic_clip.tif", dem_type="SRTM3")

    Parameters
    ----------
    bbox : tuple of float
        Bounding box in the format (xmin, ymin, xmax, ymax), in geographic coordinates (longitude, latitude).
    out_path : str, optional
        Path to save the output DEM GeoTIFF file. Defaults to "dem.tif".    
    dem_type : str, optional
        Type of DEM source. Options include "SRTM1", "SRTM3", "COP30", "COP90". Defaults to "SRTM1".    
    hgt_dir : str, optional
        Directory to store downloaded tiles. Defaults to "hgt_tiles".
    apply_correction : bool, optional
        Whether to apply WGS84ellipsoid height correction to SRTM tiles. Defaults to True.
    clip : bool, optional
        Whether to clip the output DEM to the bounding box. Defaults to False.
    clean_tiles : bool, optional
        Whether to delete the tile directory after processing. Defaults to True.

    Returns
    -------
    None
        The function saves the DEM to the specified `out_path`.

    Notes
    -----
    - Uses GDAL for mosaicking and warping.
    - Supports ellipsoid correction for SRTM1 and SRTM3.
    - Automatically creates empty tiles for missing SRTM1 data.
    """
    tile_limit=9
    
    os.makedirs(hgt_dir, exist_ok=True)
    xmin, ymin, xmax, ymax = bbox

    if dem_type == "SRTM3":
        lon_range = range(int(np.floor(xmin)), int(np.ceil(xmax)))
        lat_range = range(int(np.floor(ymin)), int(np.ceil(ymax)))
        tiles = set()
        for lon in lon_range:
            for lat in lat_range:
                tiles.add(cgiar_tile_name(lat, lon))
    else:
        lon_range = range(int(np.floor(xmin)), int(np.ceil(xmax)))
        lat_range = range(int(np.floor(ymin)), int(np.ceil(ymax)))
        tiles = [tile_name(lat, lon) for lon in lon_range for lat in lat_range]

    def chunk(lst, size):
        for i in range(0, len(lst), size):
            yield lst[i:i + size]

    hgt_paths = []
    tif_dem_types = {"COP30", "COP90", "SRTM3", "AW3D30", "FABDEM"}

    # Create a single progress bar over all tiles
    with tqdm(total=len(tiles), desc="Downloading tiles", unit="tile") as pbar:
        for batch in chunk(list(tiles), tile_limit):
            for name in batch:
                ext = ".tif" if dem_type in tif_dem_types else ".hgt"
                hgt_path = os.path.join(hgt_dir, f"{name}{ext}")

                if os.path.exists(hgt_path):
                    hgt_paths.append(hgt_path)
                    pbar.update(1)
                    continue

                downloaded = download_tile(name, hgt_dir=hgt_dir, dem_type=dem_type)
                if downloaded:
                    hgt_paths.append(downloaded)
                elif dem_type == "SRTM1":
                    create_empty_hgt(hgt_path)
                    hgt_paths.append(hgt_path)

                pbar.update(1)

    # Filter out any accidental None entries before building the VRT
    hgt_paths = [p for p in hgt_paths if p is not None and os.path.exists(p)]
    if not hgt_paths:
        raise RuntimeError(f"No valid {dem_type} tiles were found for bbox {bbox}.")

    print(f"\nProcessing {len(hgt_paths)} tiles...")

    # === Mosaic and optional correction ===
    vrt_path = os.path.splitext(out_path)[0] + ".vrt"
    gdal.BuildVRT(vrt_path, hgt_paths)

    warp_args = {
        "format": "GTiff",
        "creationOptions": ["BIGTIFF=IF_SAFER"],
    }

    if apply_correction:
        if dem_type in {"SRTM1", "SRTM3", "AW3D30"}:
            warp_args.update({
                "srcSRS": "EPSG:4326+5773",
                "dstSRS": "EPSG:4326+4979",
                "warpOptions": ["SOURCE_EXTRA=1000"],
            })
        elif dem_type in {"COP30", "COP90", "FABDEM"}:
            warp_args.update({
                "srcSRS": "EPSG:4326+3855",
                "dstSRS": "EPSG:4326+4979",
                "warpOptions": ["SOURCE_EXTRA=1000"],
            })

    if clip:
        warp_args["outputBounds"] = (xmin, ymin, xmax, ymax)

    gdal.Warp(out_path, vrt_path, **warp_args)
    label = "with ellipsoid correction" if apply_correction else "without ellipsoid correction"
    clip_label = "clipped to bbox" if clip else "full extent"
    print(f"\nDEM saved to: {out_path} ({label}, {clip_label})")

    # === Clean up ===
    if clean_tiles:
        if os.path.exists(hgt_dir):
            shutil.rmtree(hgt_dir)

# bbox = (-70.2, 43.5, -66.2, 45.8)  # xmin, ymin, xmax, ymax
# prepare_dem(bbox, out_path="srtm1_mosaic_clip.tif", dem_type="SRTM1", clip=True)
# prepare_dem(bbox, out_path="SRTM3_mosaic_clip.tif", dem_type="SRTM3", clip=True)

# # prepare_dem(bbox, out_path="cop30_mosaic.tif", dem_type="COP30")
# # prepare_dem(bbox, out_path="cop90_mosaic.tif", dem_type="COP90")


LUNAR_SOURCES = {
    # Example local or URL-accessible GeoTIFF / FLOAT.IMG path
    # e.g. downloaded from NASA PGDA / PDS / ODE
    "LOLA_128PPD": {
        "url": "https://pgda.gsfc.nasa.gov/products/95",  # check exact file link on PGDA/PDS/ODE
        "scale": 1.0,  # set to 0.5 if using integer .IMG with 0.5 m/DN scaling
    },
    "SLDEM2015": {
        "base_url": "https://imbrium.mit.edu/DATA/SLDEM2015/",  # check PGDA product 54 for exact filenames
        "scale": 1.0,
    },
}

@time_it
def prepare_lunar_dem(
    src_path,
    out_path="lunar_dem.tif",
    bbox=None,
    scale=1.0,
    nodata=-32768.0,
):
    """
    Clips and normalizes a lunar DEM (such as LOLA or SLDEM2015) to a GeoTIFF.

    Parameters
    ----------
    src_path : str or path-like
        Local raster path (.tif, .img, .jp2) or GDAL virtual path (/vsicurl/...).
    out_path : str
        Output GeoTIFF path.
    bbox : tuple of float, optional
        (xmin, ymin, xmax, ymax) in the source raster's coordinate units/degrees.
    scale : float
        Multiplicative scale factor applied to pixel values (e.g., 0.5 for scaled LOLA DN).
    nodata : float
        Output NoData value.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    scaled_vrt = os.path.splitext(out_path)[0] + "_scaled.vrt"

    if scale != 1.0:
        # Build a VRT that scales pixel DNs before warping/clipping
        src_ds = gdal.Open(src_path)
        if src_ds is None:
            raise FileNotFoundError(f"Could not open lunar DEM source: {src_path}")
        gdal.Translate(scaled_vrt, src_ds, format="VRT")
        src_ds = None

        with open(scaled_vrt, "r", encoding="utf-8") as f:
            vrt_xml = f.read()
        vrt_xml = vrt_xml.replace(
            "<SimpleSource>",
            f"<ComplexSource><ScaleRatio>{scale}</ScaleRatio><ScaleOffset>0</ScaleOffset>",
        ).replace("</SimpleSource>", "</ComplexSource>")
        with open(scaled_vrt, "w", encoding="utf-8") as f:
            f.write(vrt_xml)
        warp_input = scaled_vrt
    else:
        warp_input = src_path

    warp_args = {
        "format": "GTiff",
        "dstNodata": nodata,
        "creationOptions": ["BIGTIFF=IF_SAFER", "COMPRESS=DEFLATE"],
    }
    if bbox is not None:
        warp_args["outputBounds"] = bbox

    gdal.Warp(out_path, warp_input, **warp_args)

    if os.path.exists(scaled_vrt):
        os.remove(scaled_vrt)

    return out_path