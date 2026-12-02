"""Quick check of the installation (about a minute): builds a maze, exports the PRISM model, computes a shield and reads one mask."""
from minigrid.envs.slippery_ascii import SlipperyAsciiEnv
from tempestpy.shielding import ShieldFactory, ShieldConfig
from tempestpy.shielding.action_lookup import ActionLookup

layout = ["#######",
          "#A....#",
          "#.SSS.#",
          "#.VVV.#",
          "#....G#",
          "#######"]
env = SlipperyAsciiEnv(layout=layout, slip_forward=0.8, slip_left=0.1, slip_right=0.1, agent_mode="cardinal")
env.reset()
env.unwrapped.write_prism("model.prism")

factory = ShieldFactory("model.prism", property='Pmin=? [ F "AgentLava" ]')
lookup = ActionLookup.from_dict({"Agent_Move_East": 0, "Agent_Move_South": 1, "Agent_Move_West": 2,
                                 "Agent_Move_North": 3, "Agent_done": 4})
result = factory.build(ShieldConfig(threshold=0.0, action_lookup=lookup))
sid = factory.state_lookup.get_state_id({"xAgent": 1, "yAgent": 3, "AgentDone": False})
bits = result.query_mask(sid)
print("allowed actions at (1,3):", [i for i in range(5) if (bits >> i) & 1], "(East=0, South=1, West=2, North=3, done=4)")
print("OK")
