from minigrid.envs.slippery_ascii import SlipperyAsciiEnv
from tempestpy.shielding import ShieldFactory, ShieldConfig
from tempestpy.shielding.action_lookup import ActionLookup
from tempestpy.shielding.wrappers import PreShieldWrapper
from minigrid.wrappers import ImgObsWrapper
from sb3_contrib import MaskablePPO

from loguru import logger

# region setup
# 1. environment and model
layout = ["#######",
          "#A....#",
          "#.SSS.#",
          "#.VVV.#",
          "#....G#",
          "#######"]
env = SlipperyAsciiEnv(layout=layout, slip_forward=0.8, slip_left=0.1,
                       slip_right=0.1, agent_mode="cardinal")
env.reset()
env.unwrapped.write_prism("model.prism")

# 2. shield: property, threshold, and the glue between env and model
def obs_to_values(obs, info=None):
    x, y = env.unwrapped.agent_pos          # the observation has no position
    return {"xAgent": int(x), "yAgent": int(y), "AgentDone": False}

factory = ShieldFactory("model.prism", property='Pmin=? [ F "AgentLava" ]')
config = ShieldConfig(threshold=0.0, action_lookup=ActionLookup.from_dict({
    "Agent_Move_East": 0, "Agent_Move_South": 1, "Agent_Move_West": 2,
    "Agent_Move_North": 3, "Agent_done": 4}))
env = PreShieldWrapper(env, factory, config, obs_to_values=obs_to_values)
# endregion setup

# region train
# 3. train an agent in the shielded environment
env = ImgObsWrapper(env)                       # image only, no mission text
model = MaskablePPO("MlpPolicy", env, verbose=1)   # uses env.action_masks(); verbose=1 logs the training progress
logger.info("Started Learning")
model.learn(total_timesteps=50_000)
# endregion train
