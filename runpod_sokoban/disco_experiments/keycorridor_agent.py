"""Build the unchanged released agent from recorded Key Corridor settings."""
import math
from disco_rl import agent as official


def build_from_config(env,config):
    support=config.get('value_max_abs',300.)
    if isinstance(support,bool) or not isinstance(support,(int,float)) or not math.isfinite(support) or support<=0:
        raise ValueError('value_max_abs must be finite and positive')
    settings=official.get_settings_disco()
    settings.learning_rate=config['learning_rate']
    settings.update_rule.max_abs_value=float(support)
    return official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(),agent_settings=settings,batch_axis_name=None)
