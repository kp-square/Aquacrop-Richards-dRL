import copy
import pandas as pd
import os

# AquaCrop imports
from aquacrop.aquacrop import AquaCropModel, Crop, InitialWaterContent
from aquacrop.aquacrop.entities.irrigationManagement import IrrigationManagement
from aquacrop.aquacrop.entities.co2 import CO2
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
from aquacropGymEnv.aquacrop_env import south_carolina_cotton_config, get_crop_params, get_soil_params, discretize_soil_texture, define_soil

from multiprocessing import get_context
import time

# --- CONFIGURATION ---
ctx = get_context('spawn')
TOTAL_EVENTS = 21
MAX_ONES = 21  # Note: You changed this from 8 to 4 in your code.
# With 4, total combs = 10,903. With 8, total combs = 880,970.

# Set workers to CPU count for maximum speed
NUM_WORKERS = os.cpu_count() if os.cpu_count() else 4

_config = south_carolina_cotton_config.copy()


def worker_function(schedule_bits, soil_copy, crop_copy, config, potential_dates):
    active_schedule = []
    irrigation_count = 0
    dates = potential_dates

    for i, bit in enumerate(schedule_bits):
        if bit == 1:
            active_schedule.append({
                'Date': dates[i],
                'Depth': config['max_irr']
            })
            irrigation_count += 1

    if irrigation_count > 0:
        sch_df = pd.DataFrame(active_schedule)
        irr_method = IrrigationManagement(irrigation_method=3, Schedule=sch_df)
    else:
        irr_method = IrrigationManagement(irrigation_method=0)

    # Init WC
    init_wc_value = soil_copy.profile.th_fc.copy()
    month = int(config['planting_date'].split('/')[0])
    day = int(config['planting_date'].split('/')[1])
    year = config["simcalyear"]
    co2 = CO2(config['CO2conc'])

    model = AquaCropModel(
        f'{year}/{month}/{day}',
        f'{year}/12/31',
        config['wdf'],
        soil_copy,
        crop_copy,
        irrigation_management=irr_method,
        initial_water_content=InitialWaterContent(value=init_wc_value, wc_type='Num',
                                                  depth_layer=soil_copy.profile.Layer),
        co2_concentration=co2,
        use_richards=False,
        step_size='D'
    )

    model.run_model(till_termination=True)
    results = model.get_simulation_results()

    try:
        dry_yield = results['Dry yield (tonne/ha)'].iloc[-1]
    except:
        dry_yield = 0.0

    total_irr_cost = irrigation_count * config['max_irr'] * config['irrigation_cost']
    revenue = dry_yield * config['crop_price']
    profit = revenue - (config['fixed_cost'] + total_irr_cost)

    return (profit, dry_yield, schedule_bits)


def worker_unpacker(params):
    return worker_function(*params)


def main():
    weather_file_path = get_filepath('all_georgia_climate_daily.txt')
    weather_df = prepare_weather(weather_file_path, hourly=False)
    _config['wdf'] = weather_df
    month = int(_config['planting_date'].split('/')[0])
    day = int(_config['planting_date'].split('/')[1])

    simcalyear = _config["simcalyear"]
    crop = _config['crop']

    crop_params = get_crop_params(crop)
    crop = Crop(crop, planting_date=f'{month}/{day}', **crop_params)
    soil_texture = _config["soil_texture"]
    soil_types_d, dz, sand_d, clay_d, silt_d = discretize_soil_texture(
        soil_texture['soil_types'], soil_texture['depths'],
        soil_texture['sand'], soil_texture['silt'],
        soil_texture['clay'], False
    )

    soil = define_soil(soil_types_d, dz, sand_d, clay_d, silt_d)
    soil_params = get_soil_params()
    soil.horton_k_dash = soil_params['horton_k_dash']
    soil.horton_gamma = soil_params['horton_gamma']
    soil.k_beta = soil_params['k_beta']
    irr_method = IrrigationManagement(irrigation_method=0)

    for year in range(2003, 2024):
        _config["simcalyear"] = year
        print(f"Using {NUM_WORKERS} worker processes.")
        soil_copy = copy.deepcopy(soil)
        crop_copy = copy.deepcopy(crop)

        t1 = time.time()
        try:
            # We start the executor ONCE outside the loop to save overhead
            init_wc_value = soil_copy.profile.th_fc.copy()
            month = int(_config['planting_date'].split('/')[0])
            day = int(_config['planting_date'].split('/')[1])
            year = _config["simcalyear"]
            co2 = CO2(_config['CO2conc'])

            model = AquaCropModel(
                f'{year}/{month}/{day}',
                f'{year}/12/31',
                _config['wdf'],
                soil_copy,
                crop_copy,
                irrigation_management=irr_method,
                initial_water_content=InitialWaterContent(value=init_wc_value, wc_type='Num',
                                                          depth_layer=soil_copy.profile.Layer),
                co2_concentration=co2,
                use_richards=False,
                step_size='D'
            )

            model.run_model(till_termination=True)
            results = model.get_simulation_results()

            try:
                dry_yield = results['Dry yield (tonne/ha)'].iloc[-1]
            except:
                dry_yield = 0.0

            revenue = dry_yield * _config['crop_price']
            profit = revenue - _config['fixed_cost']
            print(f'{year} : {profit}')
        except:
            print('Error')




if __name__ == "__main__":
    main()
