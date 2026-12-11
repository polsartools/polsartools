# polsartools: geocoding core + RADARSAT-2 metadata (2026-12-06)

## What's new

**Metadata and processing history (`polsartools/meta/`)**
- Every product folder can carry `polsartools.json` (metadata, history, index map) and
  `polsartools_aux.npz` (arrays such as tie points and grid look-up tables). Single
  GeoTIFFs also get a copy in the `POLSARTOOLS` metadata domain.
- `index_map`: a chain of typed transforms (multilook, crop, grid) from any product pixel back
  to the original radar line/pixel. Affine steps collapse into one; grid steps live in the npz.
- History is recorded automatically: `time_it` captures the call and parameters, and
  `process_chunks_parallel` writes the sidecar in the output folder at the end. When the output
  size differs from the input, the step is recorded as a multilook (`azlks`, `rglks`).
  `clip` records crops. Unknown steps downgrade `geometry_status` to `partial` instead of failing.
- `pst.read_meta(path)` and `pst.show_history(path)`.

**Geocoding (`polsartools/geocoding/`, function `pst.geocode`)**
- Backward Range-Doppler terrain correction (DEM + orbit, no GCPs), GDAL only (no rasterio).
- CPU Numba kernels. Output tiles are grouped into batches; batches run in parallel processes.
  Newton zero-Doppler solve seeded from the neighbouring pixel.
- Look-up table (line, pixel, slant range, look vector, angles) cached per acquisition in
  `<product>/geocode_cache/lut_<key>/`, in original radar coordinates, so it is reused across
  multilook factors and derived products of the same scene.
- Body support: Earth (WGS84) and Moon (sphere 1737.4 km). `crs="auto"` picks UTM, or polar
  stereographic near the poles (EPSG:3413/3031 on Earth).
- DEM input: file, folder of tiles (VRT), a constant height, `"SRTM1"/"SRTM3"/"COP30"/"COP90"`
  through the existing `prepare_dem`, or any callable `bbox -> path | gdal.Dataset | (array, gt, wkt[, nodata])`.
- Value types: complex, continuous, phase/angle (resampled via cos/sin), class/cluster maps (nearest).
- Extras: local incidence angle, ellipsoid incidence, layover/shadow mask, DEM height.
- Fallback: if a folder has no full geometry (other sensors for now), `geocode` warps with
  GCPs or lat/lon rasters via GDAL (`method="geoloc"`).

**RADARSAT-2**
- `sensors/rs2_meta.py` parses `product.xml` fully (orbit state vectors, timing, SRGR, Doppler,
  calibration, tie points). `import_rs2_fp` writes the sidecar on first read.
- Other sensor readers are unchanged. They still work, and fall back to GCP geocoding.

**Standard COG (isolated)**
- `pst.export_cog(folder)` stacks a folder into one COG with band names and metadata, or use
  `geocode(..., output_format="cog")`. The internal format stays one file per element.

## Usage
```python
import polsartools as pst
pst.import_rs2_fp("RS2_folder", matrix="T3", azlks=8, rglks=2)   # writes polsartools.json
pst.filter_refined_lee("RS2_folder/T3", win=5)                    # history + index map follow
pst.geocode("RS2_folder/T3_rlee_5x5", dem="dem.tif", spacing=20)   # -> RS2_folder/T3_rlee_5x5_geo
pst.show_history("RS2_folder/T3_rlee_5x5_geo")
```

## Dependencies
Adds `numba` and `pyproj` (setup.py, requirements.txt, conda recipe, env template).

## Tests and results
- `polsartools/tests/test_geocoding.py` (8 tests) + a step in `tests/test_all.py`; all pass.
- RS-2 FQ9 (San Francisco, 2008-04-09): the solver reproduces all 392 product tie points within
  0.005 line and 0.0005 pixel. Lagrange interpolation of the given state vectors is the default
  (RS-2 velocities differ from d(pos)/dt by up to 0.4 m/s; Hermite is off by 1-3 lines).
- Full-size synthetic RS-2 scene (7416 x 4414 output at 10 m): ~17 s on 4 cores first run,
  ~1.7 s for a second product of the same scene (cached LUT).

## Known limits
- Not yet compared against SNAP on real imagery (no SNAP or real data in the build environment).
- Geoid correction (`geoid="egm96"/"egm2008"`) needs the PROJ grids installed or PROJ network
  enabled; otherwise it warns and uses 0.
- Layover/shadow mask is a per-line ray sweep (approximate). No radiometric terrain flattening yet.
- Chandrayaan-2 reader not written; ME vs PA lunar frame still to confirm.
