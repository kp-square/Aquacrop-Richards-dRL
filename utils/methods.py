from aquacrop.simulation_script import load_field_object, define_soil_texture
import argparse
import json
import pandas as pd


def str_to_bool(value: str) -> bool:
    """Converts a string representation of truth to True or False."""
    if isinstance(value, bool):  # If already a bool, return it
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid boolean value. Use 'true' or 'false'.")


def load_field_texture(sirp_id, treatment_id, use_richards):
    obj = load_field_object(sirp_id, treatment_id, 2019, 'cotton')
    if not obj:
        raise ValueError('Field not found')
    types, depths, sand, silt, clay = define_soil_texture(obj, use_richards)
    texture = {
        'soil_types': types,
        'depths': depths,
        'sand': sand,
        'silt': silt,
        'clay': clay
    }
    return texture


def load_field_irrigation(sirp_id, treatment_id):
    obj = load_field_object(sirp_id, treatment_id, 2019, 'cotton')
    if not obj:
        raise ValueError('Field not found')
    irr = obj.irr[['DATE', 'irr_depth']].copy()
    irr['DATE'] = pd.to_datetime(irr['DATE'])
    return irr


def get_ga_policy(policy_path):
    with open(policy_path, 'r') as f:
        ga_results = json.load(f)
    policy = ga_results['best_policy']
    return policy
