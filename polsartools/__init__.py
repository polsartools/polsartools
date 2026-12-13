# polsartools/__init__.py

import warnings
warnings.filterwarnings("ignore")

__version__ = "0.14"  


# Importing functions from the submodules for direct access

""" Importing sensors """
from .sensors.uavsar import import_uavsar_grd,import_uavsar_mlc
from .sensors.nisar import import_nisar_gslc,import_nisar_rslc, import_nisar_gcov
from .sensors.alos2 import import_alos2_fbd_l11,import_alos2_hbq_l11, import_alos2_wbd_l11
from .sensors.alos1 import import_alos1_l11
from .sensors.chyaan2 import import_chyaan2_fp,import_chyaan2_cp
from .sensors.rs2_fp import import_rs2_fp
from .sensors.isro_asar import import_isro_asar
# from .sensors.isro_asar_old import isro_asar_old
from .sensors.risat import import_risat_l11
from .sensors.risat_meta import read_risat_meta, check_risat_geolocation
from .sensors.s1_slc import import_s1_slc
from .sensors.s1_meta import check_s1_geolocation, find_orbit_file
from .sensors.esar import import_esar_gtc
from .sensors.sentinel1 import import_s1_grd as import_s1_grd_gcp
from .sensors.s1_grd import import_s1_grd, check_s1_grd_geolocation
from .sensors.biomass import import_biomass_l1a, import_biomass_l1b
from .sensors.alos4 import import_alos4_uwd_l11, import_alos4_hbq_l11
from .sensors.nisar_product_info import nisar_product_info
from .sensors.nisar_h5_tif import nisar_h5_tif
from .sensors.eos04 import import_eos04_l1
from .sensors.eos04_meta import eos04_field_map, check_eos04_geolocation
from .sensors.ch2_meta import read_ch2_meta, check_ch2_geolocation, prepare_ch2_dem
from .sensors.biomass_meta import read_biomass_meta, check_biomass_geolocation
from .sensors.alos_ceos import import_alos_scansar_l11, check_alos_ceos, read_alos_ceos_meta
""" Importing preprocessing modules """
from .preprocess import convert_T3_C3,convert_C3_T3, convert_S, clip, convert_C, convert_T
from .preprocess.filters import filter_boxcar, filter_refined_lee
from .preprocess import prepare_dem, mlook, simulate_CP


""" Importing polsar modules """
from .polsar.fp import grvi,nned_fp, h_a_alpha_fp, neumann_parm, prvi_fp, rvi_fp, mf3cf, mf4cf, dop_fp, yamaguchi_4c,shannon_h_fp,freeman_3c,freeman_2c,praks_parm_fp, touzi_decomposition, diversity_fp
from .polsar.cp import cprvi, dop_cp, s_omega, mf3cc, m_chi, m_delta
from .polsar.dxp import dprvi, dop_dp, prvi_dp, rvi_dp, h_alpha_dp, shannon_h_dp,dprvic, dp_desc, dprbic, dprsic, powers_dp_grd, dprbi, dprsi, powers_dp
from .polsar.dcp import mf3cd
from .polsar.others.stokes_parm import stokes_parm

""" Importing analysis modules """
from .analysis import signature_fp, plot_h_alpha_dp, plot_h_a_alpha_fp, pauli_rgb, rgb_dp, plot_h_alpha_fp, \
                        rgb, cluster_h_alpha_fp, plot_h_theta_fp,plot_h_theta_cp, plot_hc_thetac_dp, \
                            sample_rasters

""" Importing utils """
from .utils import time_it, read_rst
from  .utils.h5_info import h5_info

""" Metadata, processing history and geocoding """
from .meta import read_meta, show_history
from .geocoding import geocode, check_dem_registration, fit_geometry_offsets, apply_geometry_offsets
from .geocoding.mosaic import geocode_mosaic
from .utils.export_cog import export_cog
__all__ = [
    # SENSORS
    'import_uavsar_grd', 'import_uavsar_mlc','import_isro_asar',  'import_esar_gtc',
    # 'isro_asar_old',
    'import_nisar_gslc', 'import_nisar_rslc','import_nisar_gcov', 'nisar_product_info','nisar_h5_tif',
    'import_alos2_fbd_l11','import_alos2_hbq_l11', 'import_alos2_wbd_l11',
    'import_chyaan2_fp','import_chyaan2_cp',
    'import_rs2_fp',  
    'import_eos04_l1', 'eos04_field_map', 'check_eos04_geolocation',
    'read_ch2_meta', 'check_ch2_geolocation', 'prepare_ch2_dem', 'check_dem_registration', 'fit_geometry_offsets', 'apply_geometry_offsets',
    'import_risat_l11', 'read_risat_meta', 'check_risat_geolocation', 'import_s1_slc', 'check_s1_geolocation',
    'find_orbit_file', 'import_alos1_l11', 'import_s1_grd', 'import_s1_grd_gcp', 'check_s1_grd_geolocation',
    'import_biomass_l1a','import_biomass_l1b', 'read_biomass_meta', 'check_biomass_geolocation',
    'import_alos4_uwd_l11',
    'import_alos4_hbq_l11',
    'import_alos_scansar_l11', 'check_alos_ceos', 'read_alos_ceos_meta', 'geocode_mosaic',
    #
    'signature_fp','pauli_rgb','rgb_dp','plot_h_alpha_fp','plot_h_a_alpha_fp','cluster_h_alpha_fp',
    'plot_h_alpha_dp','rgb', 'plot_h_theta_fp','plot_h_theta_cp','plot_hc_thetac_dp','sample_rasters',
    # SPECKEL FILTERS
    'filter_refined_lee', 'filter_boxcar',
    # UTILS
    'mlook', 'clip','stokes_parm',
    'read_rst', 'time_it',
    'convert_T3_C3', 'convert_C3_T3', 'convert_S', 'simulate_CP', 'convert_C', 'convert_T',
    # FULL-POL
    'grvi', 'rvi_fp', 'mf3cf', 'mf4cf', 'dop_fp', 'prvi_fp', 'neumann_parm', 
    'nned_fp', 'freeman_3c','freeman_2c',
    'h_a_alpha_fp', 'shannon_h_fp','yamaguchi_4c',  'praks_parm_fp','touzi_decomposition',
    'diversity_fp',
    # COMPACT-POL
    'cprvi', 'dop_cp', 's_omega', 'mf3cc', 'm_chi','m_delta',                
    # DUAL-CROSS-POL
    'dprvi', 'dop_dp', 'prvi_dp', 'rvi_dp', 'h_alpha_dp', 
    'shannon_h_dp',     
    'dprvic','dp_desc',
    'dprbic','dprsic','powers_dp_grd','dprbi', 'dprsi','powers_dp',
    # DUAL-CO-POL
    'mf3cd' ,

    'prepare_dem',
    # METADATA / GEOCODING
    'geocode', 'read_meta', 'show_history', 'export_cog',
    
]
