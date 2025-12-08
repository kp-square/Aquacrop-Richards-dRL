import copy

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import numpy as np
import datetime
import random
import os
import sys


from aquacrop.aquacrop import AquaCropModel, SoilGeorgia, Crop, InitialWaterContent
# from aquacrop.aquacrop.utils import prepare_weather, get_filepath
from aquacrop.aquacrop.entities.irrigationManagement import IrrigationManagement
from aquacrop.aquacrop.entities.co2 import CO2
from aquacrop.aquacrop.utils.custom_exceptions import InvalidTexture
from .running_mean_std import RunningMeanStd
#from aquacrop.simulation_script import get_crop_params, discretize_soil_texture, define_soil

south_carolina_cotton_config = dict(
    name='south_carolina_cotton',
    gendf=None,  # generated and processed weather dataframe
    year1=2003,  # lower bound on train years
    year2=2018,  # upper bound on train years
    max_year=2023, # latest year
    crop='Cotton',  # crop type (str or CropClass)
    planting_date='04/02',  # Typical South Carolina cotton planting date (adjust as needed)
    soil='SandyLoam',  # Common soil type for cotton in SC (adjust to specific region if needed)
    dayshift=1,  # maximum number of days to simulate at start of season (randomly drawn)
    include_rain=True,  # Include rainfall in the simulation
    days_to_irr=7,  # number of days (sim steps) to take between irrigation decisions
    max_irr=19.0,  # maximum irrigation depth per event (mm) -  adjust as needed for SC
    max_irr_season=1500,  # maximum irrigation appl for season (mm) - adjust based on typical SC cotton needs
    irr_cap_half_DAP=-999,  # day after planting to half water supply (not used, keep as -999)
    init_wc=InitialWaterContent(wc_type='Pct', value=[60]),
    # initial water content (adjust based on typical SC conditions)
    crop_price=628,  # $/ton - Example cotton price (adjust to current market price)
    irrigation_cost=1.0,  # $/ha-mm - Example cost (adjust to local SC costs)
    fixed_cost=1050,  # Example fixed costs for GA cotton (adjust based on typical costs, include seed, fert, etc)
    best=np.ones(1000) * -1000,  # current best profit for each year
    observation_set='default',
    normalize_obs=True,
    normalize_reward=False,
    action_set='binary',
    forecast_lead_time=7,  # number of days perfect forecast if using observation set x
    evaluation_run=False,
    CO2conc=400, # Georgia CO2 concentration
    simcalyear=2018,
    simstartyear=2003,
    use_richards=True,
    soil_texture={'soil_types': ['LoamySand', 'Sand', 'Sand', 'Sand', 'SandyLoam', 'LoamySand' ],
                  'depths': [0.15, 0.3, 0.46, 0.61, 0.76, 0.91],
                  'sand': [85.2, 88.8, 88.8, 83.2, 79.2, 82.8],
                  'silt': [8.4, 8.8, 6.4, 10.4, 8.4, 6.8],
                  'clay': [6.4, 2.4, 4.8, 6.4, 12.4, 10.4]},

    get_weather_obs=False,
    use_intermediate_reward=False
)


def get_crop_params(crop_type):
    # source: https://open.clemson.edu/cgi/viewcontent.cgi?article=2297&context=all_theses
    cotton_params = {'CGC_CD': 0.12, 'CDC_CD': 0.10, 'CCx': 0.92, 'Kcb': 1.2, 'HI0': 0.30, 'WP': 16.5,
                     'EmergenceCD': 5, 'MaxRootingCD': 80, 'SenescenceCD': 80, 'MaturityCD': 164, 'FloweringCD': 35,
                     'Tbase': 15.6, 'HIstartCD': 50, 'YldFormCD': 85, 'Zmax': 1.1, 'Zmin': 0.3, 'SwitchGDD': 1,
                     'h1': -0.1, 'h2': -0.2, 'h50': -8.0, 'h4': -150.0, 'vrugt_z_star_coeff': 0.2, 'vrugt_non_linearity': 1.0,
                     'p_up1': 0.4, 'fshape_w1': 3.5, 'stress_adjust_param': 0.8, 'PlantPop': 80000, 'p_up2': 0.7,
                     'p_up3': 0.7, 'p_up4': 0.8}

    # I may need to test for corn later
    # source: https://extension.missouri.edu/media/wysiwyg/Extensiondata/CountyPages/Scott/Irrigation/Estimated-Water-Use-Corn-Georgia.pdf
    # source: https://www.sciencedirect.com/science/article/pii/S0378377418317128?casa_token=3li4XZy-0EIAAAAA:sz1Z1SeThgCzLiVUpZ6JqB0Le_b9ipfAZsexuLDjgHRmyLZi9jzQUP-HvFvriLw1TZioBxnjHA
    corn_params = {'CCx': 0.94, 'Zmax': 1.6, 'CGC_CD': 0.137, 'Kcb': 1.05, 'HI0': 0.58, 'WP': 33.7,
                   'EmergenceCD': 7, 'MaxRootingCD': 79, 'SenescenceCD': 105, 'Tbase': 10, 'MaturityCD': 122,
                   'FloweringCD': 15, "HIstartCD": 80, 'YldFormCD': 35, 'SwitchGDD': 1}

    params = {'cotton': cotton_params, 'corn': corn_params}
    return params[crop_type.lower()]


def define_soil(soil_types, dzz, sand, clay, silt):
    soil = SoilGeorgia(soil_type='custom', dz=dzz)
    first_layer = True
    for i, typ in enumerate(soil_types):
        try:
            soil.addSoilLayerRosetta(typ, dzz[i], sand[i], clay[i], silt[i], first_layer)
            first_layer = False
        except InvalidTexture as e:
            return None, None
    return soil

def discretize_soil_texture(soil_types, depths, sand, silt, clay, use_richards):
    dz = []
    soil_types_d = []
    sand_d, silt_d, clay_d = [], [], []
    prev = 0.0
    assert(len(soil_types) == len(depths) == len(sand) == len(silt) == len(clay))
    for i, typ in enumerate(soil_types):
        depth = round(depths[i], 2)
        prev_depth = prev  # Start from where previous layer ended
        # for normal aquacrop
        levels = [0.1, 0.1, 0.2]
        # when using richards equation
        if use_richards:
            levels = [0.02, 0.05, 0.10]
        while prev_depth < depth:
            # Determine compartment size based on current cumulative depth
            if sum(dz) < 0.2:  # First 20 cm: levels[0] m compartments
                compartment_size = levels[0]
            elif sum(dz) < 1.0:  # Next 80 cm (up to 1 m): levels[1] m compartments
                compartment_size = levels[1]
            else:  # Rest: levels[2] m compartments
                compartment_size = levels[2]

            # Calculate next depth
            next_depth = prev_depth + compartment_size

            # Handle the last compartment if remaining depth is small
            if depth - prev_depth < 1.5 * compartment_size:
                next_depth = depth


            soil_types_d.append(typ)

            dz.append(round(next_depth - prev_depth, 2))

            sand_d.append(sand[i])
            clay_d.append(clay[i])
            silt_d.append(silt[i])
            prev_depth = next_depth

        prev = depth

    # Make at least 40 layers of soil, extend the last layer
    while sum(dz) < 3.0:
        dz.append(0.20)
        soil_types_d.append(soil_types_d[-1])
        sand_d.append(sand_d[-1])
        clay_d.append(clay_d[-1])
        silt_d.append(silt_d[-1])

    return soil_types_d, dz, sand_d, clay_d, silt_d

class AquaCropEnv(gym.Env):
    """
    AquaCrop-OSPy crop environment in openai-gym style.

    Cropping system consists of a single crop on 1 HA of homogenous soil.
    Each episode consists of 1 season of this system

    Config parameters will specify the type of cropping environment.

    Every `days_to_irr` days, the agent will see an observation of the environment

    The agent will then make an irrigation decision which is passed to the environment

    This process continues until season has finished

    the seasonal profit is calculated and passed to the agent as the reward
    """

    def __init__(self, config):

        super(AquaCropEnv, self).__init__()

        self.gendf = config["gendf"]
        self.days_to_irr = config["days_to_irr"]
        self.eval = config['evaluation_run']
        self.year1 = config["year1"]
        self.year2 = config["year2"]
        self.max_year = config["max_year"]
        self.dayshift = config["dayshift"]
        self.include_rain = config["include_rain"]
        self.max_irr = config["max_irr"]
        self.init_wc = config["init_wc"]
        self.CROP_PRICE = config["crop_price"]
        self.IRRIGATION_COST = config["irrigation_cost"]
        self.FIXED_COST = config["fixed_cost"]
        self.planting_month = int(config['planting_date'].split('/')[0])
        self.planting_day = int(config['planting_date'].split('/')[1])
        self.max_irr_season = config['max_irr_season']
        self.irr_cap_half_DAP = config['irr_cap_half_DAP']
        self.name = config["name"]
        self.best = config["best"] * 1
        self.total_best = config["best"] * 1
        self.sim_start_year = config["simstartyear"]
        self.simcalyear = config["simcalyear"]
        self.CO2conc = CO2(config["CO2conc"])
        self.observation_set = config["observation_set"]
        self.normalize_obs = config["normalize_obs"]
        self.normalize_reward = config["normalize_reward"]
        self.action_set = config["action_set"]
        self.forecast_lead_time = config["forecast_lead_time"]

        self.BIOMASS_SHAPING_WEIGHT = 0.01
        self.IRRIGATION_SHAPING_PENALTY = 0.0001
        self.use_richards = config["use_richards"]
        self.soil_texture = config["soil_texture"]
        self.get_weather_obs = config["get_weather_obs"]
        self.use_intermediate_reward = config["use_intermediate_reward"]
        self.np_random = None
        self.logging = False

        # randomly drawn weather year

        if self.eval:
            self.chosen = self.year1
        else:
            self.chosen = self.np_random.choice([i for i in range(self.year1, self.year2 + 1)])

        # crop and soil choice

        crop = config['crop']


        if isinstance(crop, str):
            crop_params = get_crop_params(crop)
            self.crop = Crop(crop, planting_date=f'{self.planting_month}/{self.planting_day}', **crop_params)
        else:
            assert isinstance(crop, Crop), "crop needs to be 'str' or 'CropClass'"
            self.crop = crop

        soil_types_d, dz, sand_d, clay_d, silt_d = discretize_soil_texture(self.soil_texture['soil_types'], self.soil_texture['depths'], self.soil_texture['sand'], self.soil_texture['silt'], self.soil_texture['clay'], self.use_richards)
        soil = define_soil(soil_types_d, dz, sand_d, clay_d, silt_d)
        self.soil = soil
        # soil = config['soil']
        # if isinstance(soil, str):
        #     self.soil = Soil(soil_type=soil)
        # else:
        #     assert isinstance(soil, Soil), "soil needs to be 'str' or 'SoilClass'"
        #     self.soil = soil

        self.tsteps = 0
        # observation normalization

        # self.mean = np.array([15.9176, 7.1432, 0.0418, 80.324, 425.4326, 0.6254, 453.5077, 1074.5674, 3.7907, 5.435, 305.7597, 458.5363, 3.7782, 5.4082, 0.2229, 0.2596, 0.1485, 0.369])
        # self.std = np.array([8.7925, 1.6358, 0.1981, 46.6611, 320.2625, 0.3872, 384.7592, 320.2625, 4.5984, 1.1729, 218.8582, 262.2211, 10.4153, 1.6481, 0.4162, 0.4384, 0.3556, 0.4825])
        #
        # if not self.include_rain:
        #     self.mean = np.array([15.7957, 7.2283, 0.5467, 78.0, 275.0, 0.6138, 437.2339, 1225.0, 0.0, 5.438, 0.0, 446.0766, 0.0, 5.3841, 0.231, 0.2679, 0.1533, 0.3478])
        #     self.std = np.array([8.7308, 1.6121, 0.2642, 46.4327, 165.8312, 0.3816, 369.6546, 165.8312, 0.0, 1.1819, 0.0, 259.8382, 0.0, 1.6594, 0.4215, 0.4429, 0.3602, 0.4763])
        # # observation and action sets
        self.action_depths = []
        if self.observation_set in ['default', ]:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8 + self.days_to_irr * 2, ), dtype=np.float32)

        if self.action_set == 'smt4':
            self.action_space = spaces.Box(low=-1., high=1., shape=(4,), dtype=np.float32)

        elif self.action_set == 'depth':
            self.action_space = spaces.Box(low=-5., high=self.max_irr + 5., shape=(1,), dtype=np.float32)

        elif self.action_set == 'depth_discreet':
            self.action_depths = [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25]
            self.action_space = spaces.Discrete(len(self.action_depths))

        elif self.action_set == 'binary':
            self.action_depths = [0, self.max_irr]
            self.action_space = spaces.Discrete(len(self.action_depths))

        self.normalize_obs_obj = RunningMeanStd(shape=self.observation_space.shape)
        self.normalize_reward_obj = RunningMeanStd(shape=(1,))
        self.cumulative_reward = 0
        self.episode_observations = []
        self.seed = 0

        self.local_sum = np.zeros(self.observation_space.shape)
        self.local_sumsq = np.zeros(self.observation_space.shape)
        self.local_count = 0.0

        self.mean = np.zeros(self.observation_space.shape)
        self.var = np.ones(self.observation_space.shape)


    def states(self):
        return dict(type='float', shape=(self.observation_space.shape[0],))

    def actions(self):
        return dict(type='float', num_values=self.action_space.shape[0])

    def reset(self, seed=0, options=None):
        """
        re-initialize model and return first observation
        """
        self.cumulative_reward = 0
        self.tsteps = 0
        self.episode_observations = []
        self.local_sum = np.zeros(self.observation_space.shape)
        self.local_sumsq = np.zeros(self.observation_space.shape)
        self.local_count = 0.0

        self.wdf = self.gendf
        self.seed = seed
        self.np_random, seed = seeding.np_random()
        if not self.eval:
            if options is not None:
                self.simcalyear = self.year1 + options.get('idx_year', 0)
            else:
                self.simcalyear = int(self.np_random.integers(self.year1, self.year2 + 1))
            self.chosen = self.simcalyear

        else:
            # simulate the specified year in evaluation mode
            self.chosen = self.year2 + 1
            self.simcalyear = self.chosen
        # print(self.simcalyear)
        # irrigation cap

        if isinstance(self.max_irr_season, list):
            if isinstance(self.max_irr_season[0], list):
                self.chosen_max_irr_season = float(self.np_random.choice(self.max_irr_season[0]))
            else:
                self.chosen_max_irr_season = float(self.np_random.integers(self.max_irr_season[0], self.max_irr_season[1]))
        else:
            self.chosen_max_irr_season = self.max_irr_season * 1.

        # create and initialize model

        self.month = self.planting_month #+ self.np_random.integers(0, 2)
        self.day = self.planting_day #+ self.np_random.integers(0, 25)

        soil_copy = copy.deepcopy(self.soil)
        crop_copy = copy.deepcopy(self.crop)
        crop_copy.planting_date = f'{self.month}/{self.day}'
        init_wc_value =  self.soil.profile.th_fc #* (self.np_random.integers(70, 100)/100)
        self.model = AquaCropModel(f'{self.simcalyear}/{self.month}/{self.day}', f'{self.simcalyear}/12/31',
                                   self.wdf, soil_copy, crop_copy,
                                   irrigation_management=IrrigationManagement(irrigation_method=5,
                                                                              MaxIrr=self.chosen_max_irr_season),
                                   initial_water_content=InitialWaterContent(value=init_wc_value, wc_type='Num',
                                                                             depth_layer=self.soil.profile.Layer),
                                   # initial_water_content=self.init_wc,
                                   co2_concentration=self.CO2conc,
                                   use_richards=self.use_richards,
                                   step_size='h' if self.use_richards else 'D'
                                   )
        self.model._initialize()

        # remove rainfall from weather if requested

        if not self.include_rain:
            # self.model.weather_df[:, 2] = 0
            self.model.weather_df['Precipitation'].values[:] = 0
            self.model._weather[:, 2] = 0

        # shift the start day of simulation by specified amount
        # default 1

        if self.dayshift:
            dayshift = self.np_random.integers(1, self.dayshift + 1)
            self.model.run_model(num_steps=dayshift, initialize_model=False)

        # store irrigation events
        self.irr_sched = []

        return self.get_obs(self.model._init_cond), dict()


    def get_obs(self, InitCond):
        """
        package variables from InitCond into a numpy array
        and return as observation
        """

        # calculate relative depletion
        # taw = (th_fc - th_wp) * root_z
        # if depletion == taw, full stress.
        # high dep means time for irrigation.
        if InitCond.taw > 0:
            dep = InitCond.depletion / InitCond.taw
        else:
            dep = 0

        if self.use_richards:
            past_days = min(7, self.model._clock_struct.time_step_counter)
            start = max(0, (self.model._clock_struct.time_step_counter - past_days)*24)
            end = self.model._clock_struct.time_step_counter * 24
            forecast1_ = [sum(part) for part in np.split(self.model.weather_df.values[start:end, 1:3], past_days)]
            forecast1 = np.mean(forecast1_, axis=0).flatten()
            #forecast1 = self.model.weather_df.values[start:end, 2:4].mean(axis=0).flatten()

            # calculate sum of daily precipitation and ETo for whole season so far
            start2 = max(0, (self.model._clock_struct.time_step_counter - InitCond.dap)*24)
            forecastsum = self.model.weather_df.values[start2:end, 1:3].sum(axis=0).flatten()

            #  yesterday precipitation and ETo and irr
            start2 = max(0, (self.model._clock_struct.time_step_counter - 1)*24)
            forecast_lag1 = self.model.weather_df.values[start2:end, 1:3].sum(axis=0).flatten()

            # calculate mean daily precipitation and ETo for next N days
            start = self.model._clock_struct.time_step_counter*24
            end = start + self.forecast_lead_time * 24
            forecast2_ = [sum(part) for part in np.split(self.model.weather_df.values[start:end, 1:3], self.forecast_lead_time)]
            forecast2 = np.mean(forecast2_, axis=0).flatten()

        else:
            start = max(0, self.model._clock_struct.time_step_counter - 7)
            end = self.model._clock_struct.time_step_counter
            forecast1 = self.model.weather_df.values[start:end, 2:4].mean(axis=0).flatten()

            # calculate sum of daily precipitation and ETo for whole season so far
            start2 = max(0, self.model._clock_struct.time_step_counter - InitCond.dap)
            forecastsum = self.model.weather_df.values[start2:end, 2:4].sum(axis=0).flatten()

            #  yesterday precipitation and ETo and irr
            start2 = max(0, self.model._clock_struct.time_step_counter - 1)
            forecast_lag1 = self.model.weather_df.values[start2:end, 2:4].flatten()

            # calculate mean daily precipitation and ETo for next N days
            start = self.model._clock_struct.time_step_counter
            end = start + self.forecast_lead_time
            forecast2 = self.model.weather_df.values[start:end, 2:4].mean(axis=0).flatten()

        # state
        # calculate daily precipitation and ETo for next days_to_irr days excluding current day
        # Note that time_step_counter gets updated after the model runs for current day, so we can use as it is for next day
        #if self.get_weather_obs:
        start = (self.model._clock_struct.time_step_counter) * (24 if self.use_richards else 1)
        end = start + self.days_to_irr * (24 if self.use_richards else 1)
        next_weather_obs = self.model.weather_df.values[start:end, 2:4]  # get precipitation and ET0

        if self.use_richards:
            next_weather_obs_daily = next_weather_obs.reshape(-1, 24, 2).sum(axis=1)
        else:
            next_weather_obs_daily = next_weather_obs.copy()
        forecasts = next_weather_obs_daily.flatten()


        if self.observation_set in ['default']:
            forecast = np.concatenate([forecast1, forecastsum, forecast_lag1]).flatten()

        elif self.observation_set == 'forecast':
            forecast = np.concatenate([forecast1, forecastsum, forecast_lag1, forecast2, ]).flatten()

        # put growth stage in one-hot format


        gs = np.clip(int(self.model._init_cond.growth_stage) - 1, 0, 4)
        gs_1h = np.zeros(4)
        gs_1h[gs] = 1


        # create observation array

        obs = np.array(
            [
                dep, # root zone depletion
                InitCond.dap, # days since planting
                InitCond.irr_cum, # cumulative irrigation
                InitCond.canopy_cover, # canopy cover
                InitCond.z_root, # root length
                InitCond.biomass, # plant biomass
                self.chosen_max_irr_season - InitCond.irr_cum, # amount of water left for irrigation for the season
                InitCond.DryYield  # Dry Yield
            ]
            +
            [f for f in forecasts]
        )

        # if self.observation_set in ['default', 'forecast']:
        #     obs = np.array([
        #                        day,
        #                        month,
        #                        dep,  # root-zone depletion
        #                        InitCond.dap,  # days after planting
        #                        InitCond.irr_cum,  # irrigation used so far
        #                        InitCond.canopy_cover,
        #                        InitCond.biomass,
        #                        self.chosen_max_irr_season - InitCond.irr_cum,
        #                        # InitCond.GrowthStage,
        #                    ]
        #                    + [f for f in forecast]
        #                    # +[ir for ir in ir_sched]
        #                    + [g for g in gs_1h]
        #
        #                    , dtype=np.float32).reshape(-1)
        #
        #
        # else:
        #     assert 1 == 2, 'no obs set'
        #

        self.local_sum += obs
        self.local_sumsq += np.square(obs)
        self.local_count += 1
        # Log the observations and environment for debugging and correctness
        if self.logging:
            with open(f'ppo_running_log_{self.simcalyear}_{self.seed}.txt', 'a') as f:
                f.write( f'DaP: {InitCond.dap}, Dep: {dep:.2f}, Canopy: {InitCond.canopy_cover:.2f}, Z_root: {InitCond.z_root:.2f}, Biomass: {InitCond.biomass:.2f}, Yield: {InitCond.DryYield:.2f}\n')

        self.episode_observations.append(obs)
        if self.get_weather_obs:
            if self.normalize_obs:
                #self.normalize_obs_obj.update(np.array(self.episode_observations))
                return (np.clip((obs - self.mean) / np.sqrt(self.var + 1e-9), -10.0,
                               10.0), next_weather_obs)
            else:
                return (obs, next_weather_obs)

        if self.normalize_obs:
            #self.normalize_obs_obj.update(np.array(self.episode_observations))
            return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-9), -10.0, 10.0)
        else:
            return obs

    def step(self, action):
        """
        Take in agents action choice

        apply irrigation depth on following day

        simulate N days until next irrigation decision point

        calculate and return profit at end of season in terms of thousands

        """
        # if choosing discrete depths
        terminated, truncated = False, False
        step_reward = 0.0

        action_depth = 0.0
        new_smt = None
        if self.action_set in ['depth_discreet']:
            action_depth = self.action_depths[int(action)]
            self.model._param_struct.IrrMngt.depth = action_depth

        # if making binary yes/no irrigation decisions

        elif self.action_set in ['binary']:
            if action == 1:
                action_depth = self.max_irr  # apply max irr
            else:
                action_depth = 0

            self.model._param_struct.IrrMngt.depth = action_depth

        # if specifying depth from continuous range

        elif self.action_set in ['depth']:
            action_depth = np.clip(action[0]*self.max_irr, 0, self.max_irr)
            self.model._param_struct.IrrMngt.depth = action_depth

        # if deciding on soil-moisture targets

        elif self.action_set == 'smt4':

            new_smt = np.ones(4) * (action + 1) * 50

        start_day = self.model._init_cond.dap



        for i in range(self.days_to_irr):
            # apply depth next day, and no more events till next decision
            if self.action_set in ['depth_discreet', 'binary', 'depth']:
                self.irr_sched.append(self.model._param_struct.IrrMngt.depth)
                self.model.run_model(initialize_model=False)
                self.model._param_struct.IrrMngt.depth = 0

            # if specifying soil-moisture target,
            # irrigate if root zone soil moisture content
            # drops below threshold

            elif self.action_set == 'smt4':

                if self.model._init_cond.taw > 0:
                    dep = self.model._init_cond.depletion / self.model._init_cond.taw
                else:
                    dep = 0

                gs = int(self.model._init_cond.growth_stage) - 1
                if gs < 0 or gs > 3:
                    action_depth = 0
                else:
                    if 1 - dep < (new_smt[gs]) / 100:
                        action_depth = np.clip(self.model._init_cond.depletion, 0, self.max_irr)
                    else:
                        action_depth = 0

                self.model._param_struct.IrrMngt.depth = action_depth
                self.irr_sched.append(self.model._param_struct.IrrMngt.depth)

                self.model.run_model(initialize_model=False)

            if self.logging:
                with open(f'ppo_running_log_{self.simcalyear}_{self.seed}.txt', 'a') as f:
                    weather_step = self.model.weather_df.iloc[self.model._clock_struct.time_step_counter - 1]
                    f.write(f'Dap: {self.model._init_cond.dap}, Irrigation today: {action_depth}, Precip today: {weather_step[2]}, ET0 today: {weather_step[3]}\n')

            step_reward -= action_depth * self.IRRIGATION_COST
            action_depth = 0.0
            # termination conditions

            if self.model._clock_struct.model_is_finished is True:
                break

            now_day = self.model._init_cond.dap
            if (now_day > 0) and (now_day < start_day):
                # end of season
                break


        self.cumulative_reward += step_reward

        done = self.model._clock_struct.model_is_finished

        state = self.get_obs(self.model._init_cond)

        if done:
            terminated = True
            self.tsteps += 1

            # calculate profit
            reward = (self.CROP_PRICE * self.model._outputs.final_stats['Dry yield (tonne/ha)'].mean() - self.FIXED_COST)
            self.cumulative_reward += reward

            # keep track of best rewards in each season
            rew = self.cumulative_reward - self.best[self.chosen - self.sim_start_year]
            if rew > 0:
                self.best[self.chosen - self.sim_start_year] = reward
            if self.tsteps % 100 == 0:
                self.total_best = self.best * 1
                # print(self.chosen,self.tsteps,self.best[:self.year2].mean())
            # scale reward
            # if self.eval:
            #     reward = end_reward * 1000
            # else:
            #     reward = end_reward
            reward += step_reward

            reward = reward if self.use_intermediate_reward else self.cumulative_reward
        else:
            reward = step_reward if self.use_intermediate_reward else 0.0

        if self.normalize_reward:
            reward = reward/20

        return state, reward, terminated, truncated, dict()

    def get_mean_std(self, num_reps):
        """
        Function to get the mean and std of observations in an environment

        *Arguments:*

        `env`: `Env` : chosen environment
        `num_reps`: `int` : number of repetitions

        *Returns:*

        `mean`: `float` : mean of observations
        `std`: `float` : std of observations

        """
        self.mean = 0
        self.std = 1
        obs = []
        for i in range(num_reps):
            self.reset()

            terminated = False
            truncated = False
            while not (terminated or truncated):
                ob, r, terminated, truncated, _ = self.step(self.np_random.choice([0, 1], p=[0.9, 0.1]))
                # ob,r,d,_=self.step(-0.5)
                # ob,r,d,_=self.step(np.random.choice([-1.,0.],p=[0.9,0.1]))
                obs.append(ob)

        obs = np.vstack(obs)

        mean = obs.mean(axis=0)

        std = obs.std(axis=0)
        std[std == 0] = 1

        self.mean = mean
        self.std = std