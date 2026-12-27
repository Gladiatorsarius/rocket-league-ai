from rocket_league_ai.config.models import EnvironmentConfig, RewardComponentConfig, RewardConfig
from rocket_league_ai.environment.factory import validate_environment
from rocket_league_ai.rewards.registry import build_reward_function

config = RewardConfig(
    components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
    search_paths=("tests/fixtures",),
)
reward = build_reward_function(config)
spaces = validate_environment(EnvironmentConfig(), reward)
print("spaces:", spaces.describe())
