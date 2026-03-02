import datetime
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import math
import os
import argparse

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
MAX_ONES = 9  # Note: You changed this from 8 to 4 in your code.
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
    parser.add_argument("--num_workers", type=int, required=False, default=32)
    pargs = parser.parse_args()
    year = pargs.year
    NUM_WORKERS = pargs.num_workers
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
