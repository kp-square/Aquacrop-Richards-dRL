import copy
import numpy as np
import datetime
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import math
import os
import argparse

# AquaCrop imports
from aquacrop.aquacrop import AquaCropModel, SoilGeorgia, Crop, InitialWaterContent
from aquacrop.aquacrop.entities.irrigationManagement import IrrigationManagement
from aquacrop.aquacrop.entities.co2 import CO2
from aquacrop.aquacrop.utils.custom_exceptions import InvalidTexture
from aquacrop.aquacrop.utils import prepare_weather, get_filepath
from multiprocessing import get_context
import time

# --- CONFIGURATION ---
ctx = get_context('spawn')
TOTAL_EVENTS = 21
MAX_ONES = 21  # Note: You changed this from 8 to 4 in your code.
# With 4, total combs = 10,903. With 8, total combs = 880,970.

# Set workers to CPU count for maximum speed
NUM_WORKERS = os.cpu_count() if os.cpu_count() else 4

_config = dict(
    name='south_carolina_cotton',
    gendf=None,  # generated and processed weather dataframe
    year1=2003,  # lower bound on train years
    year2=2018,  # upper bound on train years
    max_year=2023, # latest year
    crop='Cotton',  # crop type (str or CropClass)
    planting_date='05/03',  # Typical South Carolina cotton planting date (adjust as needed)
    soil='SandyLoam',  # Common soil type for cotton in SC (adjust to specific region if needed)
    dayshift=1,  # maximum number of days to simulate at start of season (randomly drawn)
    include_rain=True,  # Include rainfall in the simulation
    days_to_irr=7,  # number of days (sim steps) to take between irrigation decisions
    max_irr=19.0,  # maximum irrigation depth per event (mm) -  adjust as needed for SC
    max_irr_season=1500,  # maximum irrigation appl for season (mm) - adjust based on typical SC cotton needs
    irr_cap_half_DAP=-999,  # day after planting to half water supply (not used, keep as -999)
    init_wc=InitialWaterContent(wc_type='Pct', value=[60]),
    # initial water content (adjust based on typical SC conditions)
    crop_price=754.87,  # $/ton - Example cotton price (adjust to current market price)
    irrigation_cost=1.17,  # $/ha-mm - Example cost (adjust to local SC costs)
    fixed_cost=2426,  # Example fixed costs for GA cotton (adjust based on typical costs, include seed, fert, etc)
    best=np.ones(1000) * -1000,  # current best profit for each year
    observation_set='default',
    normalize_obs=False,
    normalize_reward=False,
    action_set='binary',
    forecast_lead_time=7,  # number of days perfect forecast if using observation set x
    evaluation_run=False,
    CO2conc=400, # Georgia CO2 concentration
    simcalyear=2018,
    simstartyear=2003,
    use_richards=True,
    soil_texture={'soil_types': ['LoamySand', 'LoamySand', 'SandyLoam', 'LoamySand', 'LoamySand', 'LoamySand' ],
                  'depths': [0.15, 0.3, 0.46, 0.61, 0.76, 0.91],
                  'sand': [80.8, 80.8, 78.8, 82.8, 80.4, 82.8],
                  'silt': [14.8, 12.8, 10.8, 12.8, 14.8, 10.8],
                  'clay': [4.4, 6.4, 10.4, 4.4, 4.8, 6.4]},

    get_weather_obs=False,
    use_intermediate_reward=False
)


def get_crop_params(crop_type):
    # source: https://open.clemson.edu/cgi/viewcontent.cgi?article=2297&context=all_theses
    cotton_params = {'CGC_CD': 0.12, 'CDC_CD': 0.063, 'CCx': 0.92, 'Kcb': 1.15, 'HI0': 0.34, 'WP': 15.5,
                     'EmergenceCD': 4, 'MaxRootingCD': 80, 'SenescenceCD': 85, 'MaturityCD': 164, 'FloweringCD': 53,
                     'Tbase': 15.6, 'HIstartCD': 55, 'YldFormCD': 85, 'Zmax': 1.8, 'Zmin': 0.3, 'SwitchGDD': 1, 'h1': -0.1,
                     'h2': -0.2, 'h50':-8.0, 'h4': -150.0, 'vrugt_z_star_coeff': 0.2, 'vrugt_non_linearity': 1.0, 'p_up1': 0.4,
                     'fshape_w1':3.5, 'stress_adjust_param': 0.8, 'PlantPop':80000, 'p_up2': 0.7, 'p_up3': 0.7, 'p_up4': 0.8}

    # I may need to test for corn later
    # source: https://extension.missouri.edu/media/wysiwyg/Extensiondata/CountyPages/Scott/Irrigation/Estimated-Water-Use-Corn-Georgia.pdf
    # source: https://www.sciencedirect.com/science/article/pii/S0378377418317128?casa_token=3li4XZy-0EIAAAAA:sz1Z1SeThgCzLiVUpZ6JqB0Le_b9ipfAZsexuLDjgHRmyLZi9jzQUP-HvFvriLw1TZioBxnjHA
    corn_params = {'CCx': 0.94, 'Zmax': 1.6, 'CGC_CD': 0.137, 'Kcb': 1.05, 'HI0': 0.58, 'WP': 33.7,
                   'EmergenceCD': 7, 'MaxRootingCD': 79, 'SenescenceCD': 105, 'Tbase': 10, 'MaturityCD': 122,
                   'FloweringCD': 15, "HIstartCD": 80, 'YldFormCD': 35, 'SwitchGDD': 1}

    params = {'cotton': cotton_params, 'corn': corn_params}
    return params[crop_type.lower()]

def get_soil_params():
    soil_params = {'horton_k_dash': 1.0, 'horton_gamma': 10, 'k_beta': 1.0}
    return soil_params


def define_soil(soil_types, dzz, sand, clay, silt):
    soil = SoilGeorgia(soil_type='custom', dz=dzz)
    first_layer = True
    for i, typ in enumerate(soil_types):
        try:
            soil.addSoilLayerRosetta(typ, dzz[i], sand[i], clay[i], silt[i], first_layer)
            first_layer = False
        except InvalidTexture as e:
            return None
    return soil


def discretize_soil_texture(soil_types, depths, sand, silt, clay, use_richards):
    dz = []
    soil_types_d, sand_d, silt_d, clay_d = [], [], [], []
    prev = 0.0
    for i, typ in enumerate(soil_types):
        depth = round(depths[i], 2)
        prev_depth = prev
        levels = [0.02, 0.05, 0.10] if use_richards else [0.1, 0.1, 0.2]

        while prev_depth < depth:
            if sum(dz) < 0.2:
                compartment_size = levels[0]
            elif sum(dz) < 1.0:
                compartment_size = levels[1]
            else:
                compartment_size = levels[2]

            next_depth = prev_depth + compartment_size
            if depth - prev_depth < 1.5 * compartment_size: next_depth = depth

            soil_types_d.append(typ)
            dz.append(round(next_depth - prev_depth, 2))
            sand_d.append(sand[i])
            clay_d.append(clay[i])
            silt_d.append(silt[i])
            prev_depth = next_depth
        prev = depth

    while sum(dz) < 3.0:
        dz.append(0.20)
        soil_types_d.append(soil_types_d[-1])
        sand_d.append(sand_d[-1])
        clay_d.append(clay_d[-1])
        silt_d.append(silt_d[-1])

    return soil_types_d, dz, sand_d, clay_d, silt_d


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


def get_unique_sequence(index):
    limit = sum(math.comb(TOTAL_EVENTS, k) for k in range(MAX_ONES + 1))
    if not (0 <= index < limit):
        raise ValueError(f"Index must be between 0 and {limit - 1}")

    # 1. Determine Weight
    weight = 0
    for k in range(MAX_ONES + 1):
        count = math.comb(TOTAL_EVENTS, k)
        if index < count:
            weight = k
            break
        index -= count

    # 2. Combinadics
    sequence = [0] * TOTAL_EVENTS
    current_k = weight
    current_target = index
    candidate = TOTAL_EVENTS - 1

    while current_k > 0:
        val = math.comb(candidate, current_k)
        if val <= current_target:
            sequence[candidate] = 1
            current_target -= val
            current_k -= 1
        candidate -= 1

    return sequence


def main():
    parser = argparse.ArgumentParser()
    # crop_type, year, treatment_id, sirp_id, hourly, use_richards, WP, HI0, run_count
    parser.add_argument("--year", type=int, required=False, default=2019)
    pargs = parser.parse_args()
    year = pargs.year
    _config["simcalyear"] = year

    print("Initializing environment...")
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
    start_date = datetime.date(year=simcalyear, month=month, day=day)
    start_delay_days = 7
    INTERVAL_DAYS = 7
    potential_dates = [start_date + datetime.timedelta(days=start_delay_days + (i * INTERVAL_DAYS)) for
                       i in range(TOTAL_EVENTS)]

    # --- MAIN LOOP SETUP ---
    best_overall_profit = -float('inf')
    best_overall_sol = None

    # Calculate total combinations
    maxval = sum([math.comb(TOTAL_EVENTS, k) for k in range(MAX_ONES + 1)])
    print(f"Total sequences to test: {maxval}")
    print(f"Using {NUM_WORKERS} worker processes.")

    # Use a chunksize appropriate for the worker count
    # Processing in batches
    t1 = time.time()
    try:
        # We start the executor ONCE outside the loop to save overhead
        with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:

            for i in range(0, maxval, NUM_WORKERS):
                # 1. Clear params for this new batch!
                current_batch_params = []

                # 2. Define the range for this specific batch
                # Ensure we don't go over maxval
                batch_end = min(i + NUM_WORKERS, maxval)

                # 3. Generate policies for just this batch
                for idx in range(i, batch_end):
                    policy = get_unique_sequence(idx)
                    # Note: Multiprocessing will pickle soil/crop, creating copies automatically
                    current_batch_params.append((policy, soil, crop, _config, potential_dates))

                # 4. Map the worker function to this batch
                results = executor.map(worker_unpacker, current_batch_params)

                # 5. Process results immediately
                for profit, dry_yield, policy in results:
                    if profit > best_overall_profit:
                        best_overall_profit = profit
                        best_overall_sol = policy
                        print(f"New Best Found! Index {i}: Profit=${profit:.2f}, Yield={dry_yield:.2f}")

                # Optional: Progress tracker
                if i % 72 == 0:
                    print(f"Processed {batch_end}/{maxval} ({(batch_end / maxval) * 100:.1f}%)")

    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, shutting down...")
    except Exception as e:
        print(f"An error occurred: {e}")
        raise

    print("\n--- FINAL RESULTS ---")
    with (open(f'best_results_{year}.txt', 'w') as f):
        f.write(f"Best Profit: ${best_overall_profit:.2f}\n")
        f.write(f"Best Schedule: {best_overall_sol}\n")
        f.write(f"Time taken in secs: {time.time() - t1}")



if __name__ == "__main__":
    main()
