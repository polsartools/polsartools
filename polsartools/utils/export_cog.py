"""Optional export: stack a polsartools folder into one multi-band Cloud Optimized
GeoTIFF with band names and the polsartools metadata. This is an exchange format
only; processing keeps working on one file per element."""
import json
import os

from osgeo import gdal

from polsartools.utils.utils import time_it

gdal.UseExceptions()


@time_it
def export_cog(in_dir, out_path=None, files=None, compress="DEFLATE", overviews="AUTO", blocksize=512):
    """Write ``files`` (default: all rasters listed in the folder metadata, else all
    .tif/.bin) from ``in_dir`` into one COG with band descriptions.

    Examples
    --------
    >>> export_cog("RS2/T3_geo")               # -> RS2/T3_geo/T3_geo_stack.tif
    """
    from polsartools.meta.sidecar import read_meta, _tag_payload
    meta, _ = read_meta(in_dir)
    if files is None:
        names = list((meta or {}).get("outputs", {})) or sorted(os.listdir(in_dir))
        files = [os.path.join(in_dir, n) for n in names if n.lower().endswith((".tif", ".bin"))
                 and not n.endswith("_stack.tif")]
    if not files:
        raise FileNotFoundError(f"No rasters in {in_dir}")
    out_path = out_path or os.path.join(in_dir, os.path.basename(os.path.normpath(in_dir)) + "_stack.tif")
    vrt = out_path + ".vrt"
    gdal.BuildVRT(vrt, files, separate=True)
    v = gdal.Open(vrt, gdal.GA_Update)
    for i, f in enumerate(files, 1):
        v.GetRasterBand(i).SetDescription(os.path.splitext(os.path.basename(f))[0])
    v.SetMetadataItem("BAND_NAMES", json.dumps([os.path.splitext(os.path.basename(f))[0] for f in files]))
    if meta:  # default domain is carried into the COG (a COG cannot be updated afterwards)
        v.SetMetadataItem("POLSARTOOLS_META", _tag_payload(meta))
    v = None
    types = set()
    for f in files:
        d = gdal.Open(f)
        types.add(gdal.GetDataTypeName(d.GetRasterBand(1).DataType))
        d = None
    out_type = None
    if len(types) > 1:  # e.g. float bands + uint8 mask -> common type
        out_type = gdal.GDT_CFloat32 if any(t.startswith("C") for t in types) else gdal.GDT_Float32
    gdal.Translate(out_path, vrt, format="COG", outputType=out_type,
                   creationOptions=[f"COMPRESS={compress}", f"BLOCKSIZE={blocksize}", f"OVERVIEWS={overviews}",
                                    "BIGTIFF=IF_SAFER"])
    os.remove(vrt)
    print(f"Saved COG {out_path}")
    return out_path
