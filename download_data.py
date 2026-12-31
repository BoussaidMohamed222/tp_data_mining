import os
import zipfile
import shutil
import cdsapi
import xarray as xr

# Define directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_YEARS_DIR = os.path.join(DATA_DIR, "years_nc")
os.makedirs(RAW_YEARS_DIR, exist_ok=True)

FINAL_COMBINED_NC = os.path.join(DATA_DIR, "era5_land_algeria_2015_2024.nc")

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_latent_heat_flux",
    "surface_net_solar_radiation",
    "surface_net_thermal_radiation",
    "surface_sensible_heat_flux",
    "runoff",
    "total_evaporation",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "total_precipitation",
]

# Timeline: 2015 to 2024 (10 full years - complete decade as specified in project)
YEARS = [str(y) for y in range(2015, 2025)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
# Algeria bounding box: [North, West, South, East]
ALGERIA_AREA = [37.5, -9.0, 18.5, 12.0]

def download_and_extract_year(c, year):
    target_nc = os.path.join(RAW_YEARS_DIR, f"era5_land_{year}.nc")
    if os.path.exists(target_nc) and os.path.getsize(target_nc) > 100000:
        print(f"--> Year {year} already downloaded and verified ({target_nc}). Skipping.")
        return target_nc

    temp_zip = os.path.join(RAW_YEARS_DIR, f"temp_{year}.zip")
    print(f"\n=======================================================")
    print(f"Requesting Year {year} (12 variables, 12 months) from CDS...")
    print(f"=======================================================")

    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": VARIABLES,
        "year": [year],
        "month": MONTHS,
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unnamed",
        "area": ALGERIA_AREA,
    }

    c.retrieve("reanalysis-era5-land-monthly-means", request).download(temp_zip)

    # Check if downloaded file is zip or direct netcdf
    if zipfile.is_zipfile(temp_zip):
        with zipfile.ZipFile(temp_zip, 'r') as z:
            names = z.namelist()
            print(f"Zip contents for {year}: {names}")
            # Find the .nc file inside
            nc_files = [n for n in names if n.endswith('.nc')]
            if nc_files:
                z.extract(nc_files[0], RAW_YEARS_DIR)
                extracted_path = os.path.join(RAW_YEARS_DIR, nc_files[0])
                if os.path.exists(target_nc):
                    os.remove(target_nc)
                os.rename(extracted_path, target_nc)
            else:
                raise RuntimeError(f"No .nc file found in zip for year {year}: {names}")
        os.remove(temp_zip)
    else:
        # File was directly netcdf
        os.rename(temp_zip, target_nc)

    print(f"--> Saved Year {year} as {target_nc} ({os.path.getsize(target_nc)/1024/1024:.2f} MB)")
    return target_nc

def main():
    print("Initializing Copernicus CDS API client...")
    c = cdsapi.Client()

    downloaded_nc_files = []
    for y in YEARS:
        nc_file = download_and_extract_year(c, y)
        downloaded_nc_files.append(nc_file)

    print("\n=======================================================")
    print(f"All {len(YEARS)} years downloaded! Combining into single NetCDF...")
    print(f"=======================================================")

    # Combine with xarray
    ds = xr.open_mfdataset(downloaded_nc_files, combine='by_coords')
    print("Combined Dataset summary:")
    print(ds)
    ds.to_netcdf(FINAL_COMBINED_NC)
    print(f"\nSUCCESS! Master dataset saved to: {FINAL_COMBINED_NC}")

if __name__ == "__main__":
    main()
