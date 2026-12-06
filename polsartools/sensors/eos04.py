"""
eos04_l1.py  -  EOS-04 (RISAT-1A) MRS ScanSAR L1 slant-range SLC  ->  one complex
mosaic per polarisation (HH.tif, HV.tif, VH.tif, VV.tif).

Everything is in this one file:

    import_eos04_l1(in_dir, out_dir=None, overlap="top", calibration_constant=None)
        the master function: removes the burst gaps, debursts every beam, stitches
        the 8 beams into one, applies the calibration and writes a complex64 GeoTIFF
        per polarisation with the original GCPs carried over to the mosaic.

    helpers you can also call on their own
        read_band_meta, read_swaths, read_tie_points        metadata
        read_slc, read_tif, read_gcps                       tiff reading
        burst_table, save_burst_table                       burst gaps / overlaps
        deburst_beam                                        one beam, no gaps
        make_grid, OverlapMosaic                            stitching
        sigma0_db, multilook, plot_beams_db, plot_gaps,
        plot_mosaic_db, make_fcc                            plots / FCC / QGIS files

Example
    from eos04_l1 import import_eos04_l1, plot_mosaic_db, make_fcc
    files = import_eos04_l1(r"G:\\EOS4_Mosaic\\269476031", overlap="average")
    plot_mosaic_db(files["HH"])
    make_fcc(files["out_dir"], kind="pauli")

Requirements: numpy, tifffile, matplotlib  (scipy only for make_fcc geocoding)
              imagecodecs is optional but makes reading the LZW input ~20x faster.
"""
import csv
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field, asdict

import numpy as np
import tifffile

POLS = ("HH", "HV", "VH", "VV")
OVERLAP_MODES = ("top", "bottom", "average", "min", "max")
GEO_TAGS = (34735, 34736, 34737)          # GeoKeyDirectory, double and ascii params


# ===================================================================================
# 1. metadata
# ===================================================================================
@dataclass
class Burst:
    burst_id: int
    first_valid_line: int
    num_valid_lines: int
    first_valid_sample: int
    num_valid_samples: int
    first_line_time: float          # unix seconds
    first_sample_range: float       # slant range (m) of tiff column 0


@dataclass
class Beam:
    pol: str
    index: int                      # 0..7 -> imagery_<pol>_b<index>.tif
    lines_per_burst: int
    samples: int
    prf: float
    range_spacing: float
    bursts: list = field(default_factory=list)

    @property
    def start_time(self):
        return self.bursts[0].first_line_time

    @property
    def end_time(self):
        b = self.bursts[-1]
        return b.first_line_time + b.num_valid_lines / self.prf

    @property
    def near_range(self):
        return self.bursts[0].first_sample_range


@dataclass
class TiePoint:
    swath: int
    azimuth_time: float
    slant_range: float
    lat: float
    lon: float


def read_band_meta(in_dir):
    """BAND_META.txt -> dict of strings."""
    meta = {}
    with open(os.path.join(in_dir, "BAND_META.txt"), encoding="latin-1") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def _val(node, tag, cast=float):
    child = node.find(tag)
    if child is None or child.text is None:
        raise KeyError(f"<{tag}> missing under <{node.tag}>")
    return cast(child.text.strip())


def read_swaths(in_dir):
    """product.xml -> {pol: [Beam, ...]} sorted by beam index."""
    root = ET.parse(os.path.join(in_dir, "product.xml")).getroot()
    beams = {}
    for st in root.iter("swathTiming"):
        sw = st.find("swath")
        beam = Beam(pol=sw.get("pol").strip().upper(), index=int(sw.text),
                    lines_per_burst=_val(st, "linesPerBurst", int),
                    samples=_val(st, "samplesPerBurst", int),
                    prf=_val(st, "swathPRF"),
                    range_spacing=_val(st, "swathRangeSampling"))
        for b in st.find("burstList").findall("burst"):
            beam.bursts.append(Burst(
                burst_id=_val(b, "burstId", int),
                first_valid_line=_val(b, "firstValidLine", int),
                num_valid_lines=_val(b, "numValidLines", int),
                first_valid_sample=_val(b, "firstValidSample", int),
                num_valid_samples=_val(b, "numvalidSamples", int),   # ISRO spelling
                first_line_time=_val(b, "firstValidLineTime"),
                first_sample_range=_val(b, "firstSampleRange")))
        beam.bursts.sort(key=lambda x: x.burst_id)
        beams.setdefault(beam.pol, []).append(beam)
    for pol in beams:
        beams[pol].sort(key=lambda x: x.index)
    return beams


def read_tie_points(in_dir):
    """GeolocationGrid tie-points of product.xml."""
    root = ET.parse(os.path.join(in_dir, "product.xml")).getroot()
    out = []
    grid = root.find(".//GeolocationGrid")
    if grid is None:
        return out
    for sw in grid.findall("swath"):
        for tp in sw.findall("imageTiePoint"):
            ic, gc = tp.find("imageCoordinate"), tp.find("geodeticCoordinate")
            out.append(TiePoint(int(sw.get("swathId")), _val(ic, "azimuthTime"),
                                _val(ic, "slantRange"), _val(gc, "latitude"),
                                _val(gc, "longitude")))
    return out


def calibration_factor(in_dir, pol="HH", kind="sigma0"):
    """
    Amplitude factor that turns DN into calibrated backscatter:
        factor = 10^(-K/20)   so that |DN * factor|^2 = sigma0 (or beta0 / gamma0)
    """
    meta = read_band_meta(in_dir)
    key = {"sigma0": f"Calibration_Constant_{pol}",
           "beta0": f"Calibration_Constant_Beta0_{pol}",
           "gamma0": f"Calibration_Constant_Gamma0_{pol}"}[kind]
    return 10.0 ** (-float(meta[key]) / 20.0)


# ===================================================================================
# 2. tiff reading
# ===================================================================================
def beam_path(in_dir, pol, index):
    return os.path.join(in_dir, f"scene_{pol}", f"imagery_{pol}_b{index}.tif")


def _lzw_decode(data):
    """TIFF LZW (MSB first, early change) - used only when imagecodecs is missing."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    width, bitbuf, nbits, prev = 9, 0, 0, None
    for byte in data:
        bitbuf = (bitbuf << 8) | byte
        nbits += 8
        while nbits >= width:
            nbits -= width
            code = (bitbuf >> nbits) & ((1 << width) - 1)
            if code == 256:
                table, width, prev = table[:258], 9, None
                continue
            if code == 257:
                return bytes(out)
            if prev is None:
                entry = table[code]
            elif code < len(table):
                entry = table[code]
                table.append(prev + entry[:1])
            else:
                entry = prev + prev[:1]
                table.append(entry)
            out += entry
            prev = entry
            n = len(table) + 1
            width = 12 if n >= 2048 else 11 if n >= 1024 else 10 if n >= 512 else 9
        bitbuf &= (1 << nbits) - 1
    return bytes(out)


_slow_note_shown = False


def _page_array(tif):
    """Decode page 0, with the pure-Python LZW fallback if needed."""
    global _slow_note_shown
    page = tif.pages[0]
    try:
        return page.asarray()
    except ValueError:
        if page.compression != 5:
            raise
        if not _slow_note_shown:
            print("    (imagecodecs not installed - using the slow built-in LZW decoder)")
            _slow_note_shown = True
        dt = np.dtype(page.dtype).newbyteorder(tif.byteorder)
        raw = []
        for off, cnt in zip(page.dataoffsets, page.databytecounts):
            tif.filehandle.seek(off)
            raw.append(_lzw_decode(tif.filehandle.read(cnt)))
        n = int(np.prod(page.shape))
        return np.frombuffer(b"".join(raw), dtype=dt)[:n].reshape(page.shape)


def read_slc(path):
    """Input beam tiff (int16 I/Q pairs) -> complex64 (rows, cols)."""
    with tifffile.TiffFile(path) as tif:
        iq = _page_array(tif)
    slc = np.empty(iq.shape[:2], np.complex64)
    slc.real = iq[..., 0]
    slc.imag = iq[..., 1]
    return slc


def read_tif(path):
    """Any tif written by this module (HH.tif ...) -> numpy array."""
    with tifffile.TiffFile(path) as tif:
        return _page_array(tif)


def read_gcps(path):
    """GeoTIFF tie-points -> array (n, 4): col, row, lon, lat."""
    with tifffile.TiffFile(path) as tif:
        tag = tif.pages[0].tags.get(33922)
        if tag is None:
            return np.zeros((0, 4))
        tp = np.asarray(tag.value, float).reshape(-1, 6)
    return tp[:, [0, 1, 3, 4]]


def _geo_key_tags(path):
    """GeoKey tags of a source tiff, ready for tifffile's extratags."""
    tags = []
    with tifffile.TiffFile(path) as tif:
        page_tags = tif.pages[0].tags
        for code in GEO_TAGS:
            if code in page_tags:
                t = page_tags[code]
                tags.append((code, t.dtype, t.count, t.value, True))
    return tags


# ===================================================================================
# 3. burst gaps and overlaps (from the xml)
# ===================================================================================
@dataclass
class BurstRows:
    beam: int
    burst: int
    valid_start: int                # tiff row of the first valid line
    valid_end: int                  # last + 1
    gap_start: int                  # fill rows [gap_start, gap_end)
    gap_end: int
    first_line_time: float
    shift_to_next: float            # lines until the next burst starts
    overlap_next: float             # lines shared with the next burst


def burst_table(beam):
    """
    Where every burst of a beam sits in its tiff, where the fill rows (gap) are, and
    how much it overlaps the next burst in time.

    EOS-04 MRS: blocks of 233 rows, 215/216 valid, 17/18 fill rows, next burst
    ~169.5 lines later -> ~46 lines of overlap between neighbouring bursts.
    """
    rows = []
    for k, b in enumerate(beam.bursts):
        block = k * beam.lines_per_burst
        v0 = block + b.first_valid_line
        v1 = v0 + b.num_valid_lines
        if k + 1 < len(beam.bursts):
            shift = (beam.bursts[k + 1].first_line_time - b.first_line_time) * beam.prf
            overlap = b.num_valid_lines - shift
        else:
            shift = overlap = float("nan")
        rows.append(BurstRows(beam.index, b.burst_id, v0, v1, v1,
                              block + beam.lines_per_burst, b.first_line_time,
                              shift, overlap))
    return rows


def save_burst_table(in_dir, csv_path, pol="HH"):
    beams = read_swaths(in_dir)[pol]
    rows = [r for bm in beams for r in burst_table(bm)]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    return csv_path


# ===================================================================================
# 4. overlap handling, deburst, stitching
# ===================================================================================
class OverlapMosaic:
    """
    A complex canvas that layers come into one after another; `mode` decides what
    happens where a new layer meets pixels that are already filled.

      top      the layer that came FIRST stays on top (earlier burst / nearer beam)
      bottom   the layer that came LAST wins (later burst / farther beam)
      average  power is averaged:  |out|^2 = mean |layer|^2,  phase of the complex sum
      min      the layer with the smaller |S| wins
      max      the layer with the larger |S| wins

    Layers are added in acquisition order: beam 0..7, and inside a beam burst 0..n.
    Empty input pixels (exactly 0) never take part.
    """

    def __init__(self, shape, mode="top"):
        mode = mode.lower()
        if mode not in OVERLAP_MODES:
            raise ValueError(f"overlap must be one of {OVERLAP_MODES}, got {mode!r}")
        self.mode = mode
        self.data = np.zeros(shape, np.complex64)
        self.count = np.zeros(shape, np.uint8)
        self.power = np.zeros(shape, np.float32) if mode == "average" else None

    def add(self, block, row0, col0):
        """Add a complex block whose top-left pixel lands at (row0, col0)."""
        h, w = self.data.shape
        r0, c0 = max(row0, 0), max(col0, 0)
        r1, c1 = min(row0 + block.shape[0], h), min(col0 + block.shape[1], w)
        if r1 <= r0 or c1 <= c0:
            return
        src = block[r0 - row0:r1 - row0, c0 - col0:c1 - col0]
        dst = self.data[r0:r1, c0:c1]
        cnt = self.count[r0:r1, c0:c1]
        new = src != 0

        if self.mode == "top":
            take = new & (cnt == 0)
        elif self.mode == "bottom":
            take = new
        elif self.mode in ("min", "max"):
            a_new, a_old = np.abs(src), np.abs(dst)
            better = a_new < a_old if self.mode == "min" else a_new > a_old
            take = new & ((cnt == 0) | better)
        else:                                          # average
            dst[new] += src[new]
            self.power[r0:r1, c0:c1][new] += (src.real[new] ** 2 + src.imag[new] ** 2)
            cnt[new] += 1
            return
        dst[take] = src[take]
        cnt[new] = np.minimum(cnt[new].astype(np.uint16) + 1, 255).astype(np.uint8)

    def result(self):
        if self.mode != "average":
            return self.data
        out = np.zeros_like(self.data)
        many = self.count > 1
        one = self.count == 1
        out[one] = self.data[one]
        amp = np.sqrt(self.power[many] / self.count[many])
        phase = np.angle(self.data[many])
        out[many] = (amp * np.exp(1j * phase)).astype(np.complex64)
        return out


@dataclass
class Grid:
    """Common mosaic grid: row = (t - t_ref) * prf, col = (range - r_ref) / spacing."""
    t_ref: float
    r_ref: float
    prf: float
    range_spacing: float
    rows: int
    cols: int

    def row_of(self, t):
        return (np.asarray(t) - self.t_ref) * self.prf

    def col_of(self, r):
        return (np.asarray(r) - self.r_ref) / self.range_spacing


def make_grid(beams_by_pol):
    beams = [b for lst in beams_by_pol.values() for b in lst]
    prf, dr = beams[0].prf, beams[0].range_spacing
    for b in beams:
        if abs(b.prf - prf) > 1e-6 or abs(b.range_spacing - dr) > 1e-6:
            raise ValueError("beams differ in PRF / range spacing - cannot stitch "
                             "without resampling")
    t_ref = min(b.start_time for b in beams)
    r_ref = min(b.near_range for b in beams)
    t_end = max(b.end_time for b in beams)
    r_end = max(b.near_range + b.samples * dr for b in beams)
    return Grid(t_ref, r_ref, prf, dr,
                rows=int(math.ceil((t_end - t_ref) * prf)) + 1,
                cols=int(math.ceil((r_end - r_ref) / dr)) + 1)


def _burst_blocks(slc, beam, grid):
    """
    Yield (block, row0, col0) for every burst: only its valid rows / columns (the
    gap rows are dropped here), and its position on the grid from its own time and
    range.
    """
    expected = beam.lines_per_burst * len(beam.bursts)
    if slc.shape[0] != expected:
        raise ValueError(f"{beam.pol} b{beam.index}: tiff has {slc.shape[0]} rows, "
                         f"xml expects {expected}")
    for b, row in zip(beam.bursts, burst_table(beam)):
        s0, s1 = b.first_valid_sample, b.first_valid_sample + b.num_valid_samples
        block = slc[row.valid_start:row.valid_end, s0:s1]
        row0 = int(round(float(grid.row_of(b.first_line_time))))
        col0 = int(round(float(grid.col_of(b.first_sample_range)))) + s0
        yield block, row0, col0


def deburst_beam(slc, beam, overlap="top"):
    """One beam on its own: gap rows removed, burst overlaps resolved by `overlap`."""
    grid = make_grid({beam.pol: [beam]})
    canvas = OverlapMosaic((grid.rows, grid.cols), overlap)
    for block, r0, c0 in _burst_blocks(slc, beam, grid):
        canvas.add(block, r0, c0)
    return canvas.result()


def _beam_gcps_on_grid(path, beam, grid):
    """
    GCPs of an input beam tiff (col, row in the gapped tiff) moved onto the mosaic:
    row -> burst + line -> azimuth time -> mosaic row,  col -> slant range -> mosaic col.
    """
    out = []
    for col, row, lon, lat in read_gcps(path):
        k = min(int(row // beam.lines_per_burst), len(beam.bursts) - 1)
        b = beam.bursts[k]
        line = row - k * beam.lines_per_burst - b.first_valid_line
        # same integer offsets as the data in _burst_blocks, so GCPs and pixels agree
        row0 = int(round(float(grid.row_of(b.first_line_time))))
        col0 = int(round(float(grid.col_of(b.first_sample_range))))
        out.append((col0 + col, row0 + line, lon, lat))
    return out


def _dedupe_gcps(gcps, tol=0.5):
    seen, out = set(), []
    for c, r, lon, lat in gcps:
        key = (round(c / tol), round(r / tol))
        if key not in seen:
            seen.add(key)
            out.append((c, r, lon, lat))
    return out


def _gcp_tag(gcps):
    """[(col, row, lon, lat), ...] -> ModelTiepointTag for tifffile's extratags."""
    tp = []
    for c, r, lon, lat in gcps:
        tp += [float(c), float(r), 0.0, float(lon), float(lat), 0.0]
    return (33922, "d", len(tp), tuple(tp), True)


def write_complex_tif(path, data, gcps, geo_tags, description="", tile=256):
    """Single-band complex64 GeoTIFF; gcps = [(col, row, lon, lat), ...]."""
    tags = list(geo_tags)
    if len(gcps):
        tags.append(_gcp_tag(gcps))
    if description:
        tags.append((42112, "s", 0,
                     f'<GDALMetadata><Item name="DESCRIPTION" sample="0" '
                     f'role="description">{description}</Item></GDALMetadata>', True))
    tifffile.imwrite(path, data.astype(np.complex64, copy=False), photometric="minisblack",
                     tile=(tile, tile), compression="zlib", bigtiff=data.nbytes > 3.5e9,
                     extratags=tags, metadata=None)


# ===================================================================================
# 5. the master function
# ===================================================================================
def import_eos04_l1(in_dir, out_dir=None, overlap="top", calibration_constant=None,
                    pols=None, verbose=True):
    """
    EOS-04 MRS ScanSAR L1 (slant range SLC, 8 beams) -> one complex64 GeoTIFF per
    polarisation: HH.tif, HV.tif, VH.tif, VV.tif.

    in_dir               product folder (product.xml, BAND_META.txt, scene_HH/ ...)
    out_dir              output folder, created if missing (default <in_dir>/mosaic)
    overlap              'top' | 'bottom' | 'average' | 'min' | 'max'
                         what to do where bursts or neighbouring beams overlap
                         (see OverlapMosaic). 'top' and 'bottom' keep the original
                         complex values untouched.
    calibration_constant float multiplied to the complex data. For sigma0 use
                         10**(-K/20) with K from BAND_META (calibration_factor()
                         does this). None -> that value is taken per polarisation
                         from BAND_META.txt. 1.0 -> raw DN.
    pols                 subset of ('HH','HV','VH','VV'); default all in the product

    Steps per polarisation:
      every burst of every beam -> valid rows/cols only (burst gaps dropped)
      -> placed on one (azimuth time, slant range) grid -> overlaps resolved
      -> multiplied by the calibration constant -> written with the GCPs of the
      input beam tiffs moved onto the mosaic grid.

    Returns {'HH': path, ..., 'out_dir': path, 'grid': Grid}.
    """
    t_start = time.time()
    overlap = overlap.lower()
    if overlap not in OVERLAP_MODES:
        raise ValueError(f"overlap must be one of {OVERLAP_MODES}")

    beams = read_swaths(in_dir)
    meta = read_band_meta(in_dir)
    pols = [p.upper() for p in (pols or [p for p in POLS if p in beams])]
    out_dir = out_dir or os.path.join(in_dir, "mosaic")
    os.makedirs(out_dir, exist_ok=True)

    grid = make_grid({p: beams[p] for p in pols})
    log = print if verbose else (lambda *a, **k: None)
    log(f"EOS-04 {meta.get('ProductID', '')}: {len(beams[pols[0]])} beams, pols {pols}, "
        f"mosaic {grid.rows} x {grid.cols}, overlap='{overlap}'")

    result = {"out_dir": out_dir, "grid": grid}
    info = {"product": meta.get("ProductID"), "date": meta.get("DateOfPass"),
            "overlap": overlap, "rows": grid.rows, "cols": grid.cols,
            "t_ref": grid.t_ref, "r_ref": grid.r_ref, "prf": grid.prf,
            "range_spacing": grid.range_spacing, "calibration": {},
            "orientation": "row 0 = first line in time, col 0 = near range"}

    for pol in pols:
        if calibration_constant is None:
            factor = calibration_factor(in_dir, pol)
        else:
            factor = float(calibration_constant)
        info["calibration"][pol] = factor

        canvas = OverlapMosaic((grid.rows, grid.cols), overlap)
        gcps, geo_tags = [], None
        for beam in beams[pol]:
            t0 = time.time()
            path = beam_path(in_dir, pol, beam.index)
            slc = read_slc(path)
            for block, r0, c0 in _burst_blocks(slc, beam, grid):
                canvas.add(block, r0, c0)
            gcps += _beam_gcps_on_grid(path, beam, grid)
            if geo_tags is None:
                geo_tags = _geo_key_tags(path)
            log(f"  {pol} b{beam.index}: {len(beam.bursts)} bursts  ({time.time() - t0:.0f} s)")
            del slc

        mosaic = canvas.result()
        del canvas
        if factor != 1.0:
            mosaic *= np.float32(factor)

        out = os.path.join(out_dir, f"{pol}.tif")
        write_complex_tif(out, mosaic, _dedupe_gcps(gcps), geo_tags or [],
                          f"EOS-04 {meta.get('ProductID', '')} {pol} mosaic, "
                          f"overlap={overlap}, factor={factor:.6g}")
        filled = np.count_nonzero(mosaic) / mosaic.size
        log(f"  -> {out}  ({100 * filled:.1f} % filled, {len(_dedupe_gcps(gcps))} GCPs)")
        result[pol] = out
        del mosaic

    with open(os.path.join(out_dir, "mosaic_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"done in {time.time() - t_start:.0f} s")
    return result


# ===================================================================================
# 6. dB, plots
# ===================================================================================
def sigma0_db(slc, fill_power=0.0):
    """|S|^2 in dB, NaN where there is no data (|S|^2 <= fill_power)."""
    p = slc.real.astype(np.float32) ** 2 + slc.imag.astype(np.float32) ** 2
    p[p <= fill_power] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return (10.0 * np.log10(p)).astype(np.float32)


def multilook(power, looks_az=1, looks_rg=2):
    """Mean of the finite pixels in looks_az x looks_rg cells (linear power)."""
    h = (power.shape[0] // looks_az) * looks_az
    w = (power.shape[1] // looks_rg) * looks_rg
    blk = power[:h, :w].reshape(h // looks_az, looks_az, w // looks_rg, looks_rg)
    ok = np.isfinite(blk)
    n = ok.sum(axis=(1, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (np.where(ok, blk, 0).sum(axis=(1, 3)) / n).astype(np.float32)
    out[n == 0] = np.nan
    return out


def _db_looked(db, looks_az, looks_rg):
    lin = multilook(10.0 ** (db / 10.0), looks_az, looks_rg)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(lin)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _gray(plt):
    c = plt.get_cmap("gray").copy()
    c.set_bad("black")
    return c


def plot_beams_db(in_dir, pol="HH", beams=(0, 1), out_dir=None, looks_rg=3,
                  vmin=-25, vmax=5):
    """
    Raw beams (gaps still in) as sigma0 dB, side by side; dB arrays saved as tif.
    Returns the png path.
    """
    plt = _plt()
    out_dir = out_dir or os.path.join(in_dir, "mosaic", "raw_beams")
    os.makedirs(out_dir, exist_ok=True)
    k_db = -20 * math.log10(calibration_factor(in_dir, pol))
    fig, axes = plt.subplots(1, len(beams), figsize=(5.5 * len(beams), 12),
                             constrained_layout=True, squeeze=False)
    im = None
    for ax, b in zip(axes[0], beams):
        path = beam_path(in_dir, pol, b)
        db = sigma0_db(read_slc(path), fill_power=4.0) - k_db     # |DN|<=1 = fill
        tags = _geo_key_tags(path)
        gcps = read_gcps(path)
        if len(gcps):
            tags.append(_gcp_tag(gcps))
        tifffile.imwrite(os.path.join(out_dir, f"{pol}_b{b}_sigma0_dB.tif"), db,
                         compression="zlib", metadata=None, extratags=tags)
        im = ax.imshow(_db_looked(db, 1, looks_rg), cmap=_gray(plt), vmin=vmin, vmax=vmax,
                       origin="lower", interpolation="nearest",
                       aspect=22.66 / (7.195 * looks_rg))
        ax.set_title(f"{pol} b{b} (raw, burst gaps visible)")
        ax.set_xlabel(f"range sample (/{looks_rg})")
        ax.set_ylabel("tiff row")
    fig.colorbar(im, ax=axes, shrink=0.6, label=r"$\sigma^0$ (dB)")
    png = os.path.join(out_dir, f"{pol}_b{'_b'.join(map(str, beams))}_sigma0_dB.png")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    return png


def plot_gaps(in_dir, pol="HH", beam=0, out_png=None, looks_rg=3, vmin=-25, vmax=5):
    """One raw beam with the xml gap rows shaded red."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    bm = read_swaths(in_dir)[pol][beam]
    k_db = -20 * math.log10(calibration_factor(in_dir, pol))
    db = _db_looked(sigma0_db(read_slc(beam_path(in_dir, pol, beam)), 4.0) - k_db,
                    1, looks_rg)
    fig, ax = plt.subplots(figsize=(6, 12), constrained_layout=True)
    ax.imshow(db, cmap=_gray(plt), vmin=vmin, vmax=vmax, origin="lower",
              interpolation="nearest", aspect=22.66 / (7.195 * looks_rg))
    for r in burst_table(bm):
        ax.add_patch(Rectangle((-0.5, r.gap_start - 0.5), db.shape[1],
                               r.gap_end - r.gap_start, color="red", alpha=0.35, lw=0))
    ax.set_title(f"{pol} b{beam}: xml gap rows (red)")
    out_png = out_png or os.path.join(in_dir, "mosaic", f"{pol}_b{beam}_gaps.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def plot_mosaic_db(tif_path, out_png=None, looks_az=1, looks_rg=3, vmin=-25, vmax=5):
    """sigma0 dB of one mosaic tif (e.g. HH.tif) in one plot."""
    plt = _plt()
    db = _db_looked(sigma0_db(read_tif(tif_path)), looks_az, looks_rg)
    fig, ax = plt.subplots(figsize=(15, 8), constrained_layout=True)
    im = ax.imshow(db, cmap=_gray(plt), vmin=vmin, vmax=vmax, origin="lower",
                   interpolation="nearest",
                   aspect=(22.66 * looks_az) / (7.195 * looks_rg))
    ax.set_title(f"{os.path.basename(tif_path)} - debursted, beams stitched")
    ax.set_xlabel(f"range sample (/{looks_rg})")
    ax.set_ylabel(f"azimuth row (/{looks_az})")
    fig.colorbar(im, ax=ax, shrink=0.8, label=r"$\sigma^0$ (dB)")
    out_png = out_png or os.path.splitext(tif_path)[0] + "_sigma0_dB.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


# ===================================================================================
# 7. false colour composites + QGIS-ready (lat/lon) files
# ===================================================================================
FCC_KINDS = {
    "pauli": ("Pauli  R |HH-VV|  G |HV+VH|  B |HH+VV|"),
    "hh_hv_vv": ("R HH  G HV  B VV"),
    "vv_vh_ratio": ("R VV  G VH  B VV/VH"),
}


def _fcc_channels(out_dir, kind, looks_az, looks_rg):
    def load(p):
        return read_tif(os.path.join(out_dir, f"{p}.tif"))

    def pw(z):
        p = z.real.astype(np.float32) ** 2 + z.imag.astype(np.float32) ** 2
        p[p <= 0] = np.nan
        return multilook(p, looks_az, looks_rg)

    if kind == "pauli":
        hh, vv = load("HH"), load("VV")
        dbl, surf = pw((hh - vv) / np.sqrt(2)), pw((hh + vv) / np.sqrt(2))
        del hh, vv
        vol = pw((load("HV") + load("VH")) / np.sqrt(2))
        return [dbl, vol, surf]
    if kind == "hh_hv_vv":
        return [pw(load("HH")), pw(load("HV")), pw(load("VV"))]
    if kind == "vv_vh_ratio":
        vv, vh = pw(load("VV")), pw(load("VH"))
        return [vv, vh, vv / vh]
    raise ValueError(f"kind must be one of {list(FCC_KINDS)}")


def _box(power, size):
    if size <= 1:
        return power
    from scipy.ndimage import uniform_filter
    ok = np.isfinite(power)
    s = uniform_filter(np.where(ok, power, 0).astype(np.float64), size)
    n = uniform_filter(ok.astype(np.float64), size)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (s / n).astype(np.float32)
    out[~ok] = np.nan
    return out


def _geocode_maps(gcps, shape, looks_az, looks_rg, step, coarse=8):
    """Inverse maps (row, col in the looked image) for a regular lat/lon grid."""
    from scipy.interpolate import griddata
    from scipy.ndimage import map_coordinates
    col = (gcps[:, 0] + 0.5) / looks_rg - 0.5
    row = (gcps[:, 1] + 0.5) / looks_az - 0.5
    lon, lat = gcps[:, 2], gcps[:, 3]

    lon0 = math.floor(lon.min() / step) * step - 2 * step
    lat0 = math.ceil(lat.max() / step) * step + 2 * step
    nx = int(math.ceil((lon.max() - lon0) / step)) + 3
    ny = int(math.ceil((lat0 - lat.min()) / step)) + 3

    # 3rd-order polynomial for the parts outside the GCP cloud
    x0, y0 = lon.mean(), lat.mean()

    def terms(x, y):
        return np.column_stack([(x - x0) ** i * (y - y0) ** j
                                for i in range(4) for j in range(4 - i)])
    a = terms(lon, lat)
    cr = np.linalg.lstsq(a, row, rcond=None)[0]
    cc = np.linalg.lstsq(a, col, rcond=None)[0]

    gy = np.arange(0, ny + coarse, coarse)
    gx = np.arange(0, nx + coarse, coarse)
    LON, LAT = np.meshgrid(lon0 + (gx + 0.5) * step, lat0 - (gy + 0.5) * step)
    r = griddata((lon, lat), row, (LON, LAT), method="linear")
    c = griddata((lon, lat), col, (LON, LAT), method="linear")
    out = np.isnan(r) | np.isnan(c)
    if out.any():
        t = terms(LON[out], LAT[out])
        r[out], c[out] = t @ cr, t @ cc

    rmap = np.empty((ny, nx), np.float32)
    cmap = np.empty((ny, nx), np.float32)
    fx = np.arange(nx, dtype=np.float32) / coarse
    for y0_ in range(0, ny, 512):
        y1_ = min(y0_ + 512, ny)
        yy, xx = np.meshgrid(np.arange(y0_, y1_, dtype=np.float32) / coarse, fx,
                             indexing="ij")
        rmap[y0_:y1_] = map_coordinates(r, [yy, xx], order=1, mode="nearest")
        cmap[y0_:y1_] = map_coordinates(c, [yy, xx], order=1, mode="nearest")
    h, w = shape
    bad = (rmap < -0.5) | (rmap > h - 0.5) | (cmap < -0.5) | (cmap > w - 0.5)
    rmap[bad] = np.nan
    cmap[bad] = np.nan
    return rmap, cmap, lon0, lat0


def _warp_nearest(img, rmap, cmap):
    out = np.full(rmap.shape, np.nan, np.float32)
    ok = np.isfinite(rmap)
    r = np.clip(np.rint(rmap[ok]).astype(int), 0, img.shape[0] - 1)
    c = np.clip(np.rint(cmap[ok]).astype(int), 0, img.shape[1] - 1)
    out[ok] = img[r, c]
    return out


def make_fcc(out_dir, kind="pauli", looks_az=1, looks_rg=2, smooth=3,
             pixel_deg=0.00025, geocode=True):
    """
    False colour composite from HH/HV/VH/VV.tif in out_dir.

    Writes  FCC_<kind>.png             radar geometry
            FCC_<kind>_geo.tif         RGBA on a regular lat/lon grid (EPSG:4326),
                                       opens directly in QGIS   (geocode=True)
            FCC_<kind>_map.png         the same with lat/lon axes (geocode=True)
    Each channel is stretched 2-98 % in dB. Returns the list of written files.
    """
    plt = _plt()
    chans = [_box(c, smooth) for c in _fcc_channels(out_dir, kind, looks_az, looks_rg)]
    rgb = []
    for c in chans:
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 10.0 * np.log10(c)
        v = d[np.isfinite(d)]
        lo, hi = np.percentile(v, [2, 98])
        rgb.append(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1))
    rgb = np.dstack(rgb).astype(np.float32)
    written = []

    title = FCC_KINDS[kind]
    fig, ax = plt.subplots(figsize=(15, 8), constrained_layout=True)
    ax.imshow(np.nan_to_num(rgb), origin="lower", interpolation="nearest",
              aspect=(22.66 * looks_az) / (7.195 * looks_rg))
    ax.set_title(title)
    png = os.path.join(out_dir, f"FCC_{kind}.png")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    written.append(png)

    if geocode:
        gcps = read_gcps(os.path.join(out_dir, "HH.tif"))
        rmap, cmap, lon0, lat0 = _geocode_maps(gcps, rgb.shape[:2], looks_az, looks_rg,
                                               pixel_deg)
        geo = np.dstack([_warp_nearest(rgb[..., i], rmap, cmap) for i in range(3)])
        ok = np.isfinite(geo).all(axis=2)
        rgba = np.zeros(geo.shape[:2] + (4,), np.uint8)
        rgba[..., :3] = np.round(np.nan_to_num(geo) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(ok, 255, 0)
        tif = os.path.join(out_dir, f"FCC_{kind}_geo.tif")
        tifffile.imwrite(tif, rgba, photometric="rgb", extrasamples=("unassalpha",),
                         compression="zlib", tile=(256, 256), metadata=None, extratags=[
                             (33550, "d", 3, (pixel_deg, pixel_deg, 0.0), True),
                             (33922, "d", 6, (0.0, 0.0, 0.0, lon0, lat0, 0.0), True),
                             (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1,
                                               2048, 0, 1, 4326), True)])
        written.append(tif)

        ext = (lon0, lon0 + geo.shape[1] * pixel_deg, lat0 - geo.shape[0] * pixel_deg, lat0)
        coslat = math.cos(math.radians((ext[2] + ext[3]) / 2))
        fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)
        ax.imshow(np.nan_to_num(geo), extent=ext, aspect=1 / coslat, interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("longitude (°E)")
        ax.set_ylabel("latitude (°N)")
        png = os.path.join(out_dir, f"FCC_{kind}_map.png")
        fig.savefig(png, dpi=200)
        plt.close(fig)
        written.append(png)
    return written


# ===================================================================================
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="EOS-04 L1 ScanSAR -> HH/HV/VH/VV.tif mosaics")
    ap.add_argument("in_dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--overlap", default="top", choices=OVERLAP_MODES)
    ap.add_argument("--calibration-constant", type=float, default=None,
                    help="multiplied to the data; default 10^(-K/20) from BAND_META")
    ap.add_argument("--plots", action="store_true", help="also dB plots and Pauli FCC")
    a = ap.parse_args()

    files = import_eos04_l1(a.in_dir, a.out_dir, a.overlap, a.calibration_constant)
    if a.plots:
        plot_beams_db(a.in_dir)
        plot_gaps(a.in_dir)
        for p in POLS:
            if p in files:
                plot_mosaic_db(files[p])
        if all(p in files for p in POLS):
            for kind in FCC_KINDS:
                make_fcc(files["out_dir"], kind)
