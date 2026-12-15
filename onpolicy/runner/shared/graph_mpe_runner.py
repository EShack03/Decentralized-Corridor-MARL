import datetime
import time
import io, cProfile, pstats
import numpy as np
from numpy import ndarray as arr
from typing import Tuple
import torch
from onpolicy.runner.shared.base_runner import Runner
from onpolicy.runner.shared.eval_metrics_logger import create_logger
import wandb
import imageio
import csv
import os

# from multiagent.custom_scenarios.mpe_to_bluesky_bridge import BlueSkyBridge
# import matplotlib.pyplot as plt
def _t2n(x):
	return x.detach().cpu().numpy()


def _filter_trace_rows(world, scen, episode, step, writer, sep=0.1524):
	"""Diagnostic logger: one row per agent per step, for locating where the
	sequential-corridor conflict happens relative to physical corridor
	membership. Columns: current_tube (assigned corridor), s_along (progress
	along that tube), in_tube (geometric containment, 0 in the junction gap),
	min_sep / los (nearest neighbour + LoS flag, sep in km = 500 ft), and the
	nearest in-line leader with the heading-difference the gate keys on.
	Side-effect-free; wrapped so it can never break an eval run."""
	try:
		ags = world.agents
		P = np.array([[a.state.p_pos[0], a.state.p_pos[1]] for a in ags], dtype=np.float64)
		TH = np.array([float(a.state.theta) for a in ags], dtype=np.float64)
		SP = np.array([float(a.state.speed) for a in ags], dtype=np.float64)
		tp = getattr(world, "tube_params", None)
		ct = getattr(scen, "current_tube", None)
		pr = getattr(scen, "phase_reached", None)   # furthest valid stage on the current tube
		if isinstance(tp, dict):                    # single-corridor scenario: one tube, no current_tube
			tp = [tp]
			if ct is None:
				ct = np.zeros(len(ags), dtype=int)
		ntubes = len(tp) if tp is not None else 0
		na = len(ags)
		for i in range(na):
			min_sep, lead_id, lead_d, hd = np.inf, -1, np.inf, float("nan")
			hvec = np.array([np.cos(TH[i]), np.sin(TH[i])])
			for j in range(na):
				if j == i:
					continue
				rel = P[j] - P[i]
				d = float(np.linalg.norm(rel))
				if d < min_sep:
					min_sep = d
				if float(np.dot(rel, hvec)) > 0.0 and d < lead_d:   # j is ahead of i
					lead_d, lead_id = d, j
					dh = TH[j] - TH[i]
					hd = abs((dh + np.pi) % (2.0 * np.pi) - np.pi)  # wrap to [0, pi]
			tb = int(ct[i]) if ct is not None else -1
			s, in_tube = float("nan"), -1
			lat, hw, L = float("nan"), float("nan"), float("nan")
			if tp is not None and 0 <= tb < len(tp):                # geometric in_tube
				en = np.asarray(tp[tb]["entrance"], dtype=np.float64)
				ex = np.asarray(tp[tb]["exit"], dtype=np.float64)
				hw = float(tp[tb]["half_width"])
				ax = ex - en
				L = float(np.linalg.norm(ax)) + 1e-9
				e = ax / L
				n = np.array([-e[1], e[0]])
				s = float(np.dot(P[i] - en, e))
				lat = float(np.dot(P[i] - en, n))
				in_tube = int((-1e-6 <= s <= L + 1e-6) and (abs(lat) <= hw))
			ph = int(pr[i]) if pr is not None else -1
			st = int(bool(getattr(ags[i], "status", False)))
			writer.writerow([episode, step, i, f"{P[i, 0]:.4f}", f"{P[i, 1]:.4f}",
				f"{TH[i]:.4f}", f"{SP[i]:.4f}", tb, f"{s:.4f}", in_tube,
				f"{min_sep:.4f}", int(min_sep < sep), lead_id,
				f"{lead_d:.4f}" if np.isfinite(lead_d) else "nan",
				f"{hd:.4f}" if np.isfinite(hd) else "nan",
				f"{lat:.4f}", f"{hw:.4f}", f"{L:.4f}", ph, st, ntubes])
	except Exception:
		pass


class GMPERunner(Runner):
	"""
		Runner class to perform training, evaluation and data 
		collection for the MPEs. See parent class for details
	"""
	dt = 1.0
	def __init__(self, config):
		super(GMPERunner, self).__init__(config)
		self.num_total_episode = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

		# ---- Stage-3B Part B: barrier reward shaping ----
		# The policy is taught to keep clear of the unsafe set by subtracting a
		# penalty  lambda * relu(margin - h_ego)  from the environment reward of
		# every agent-step before it enters the buffer, where h_ego is the value
		# of the barrier (Stage-1 weights) at that agent's current ego-graph.
		# Stage 3A showed that a filter alone during training lets the policy
		# offload safety onto it; the shaping penalty makes the policy itself
		# responsible. Whether the filter also runs in the loop is set by
		# --filter_in_loop in train_mpe.py (see collect_with_mask).
		self.barrier_reward_coef = getattr(self.all_args, "barrier_reward_coef", 0.0)
		self.barrier_reward_margin = getattr(self.all_args, "barrier_reward_margin", 2.0)
		self._barrier_shape_on = (self.barrier_reward_coef > 0.0 and
							getattr(self.trainer, "barrier_net", None) is not None)
		self._shape_log_ctr = 0
		if self._barrier_shape_on:
			print(f"[3B] reward shaping ON: coef={self.barrier_reward_coef} "
				f"margin={self.barrier_reward_margin}")

		# The ego-frame safety filter (EgoSafetyFilter) is attached here by
		# train_mpe.py AFTER the runner is built, so it can share this runner's
		# trainer.barrier_net instance (filter and shaping use one barrier).
		# None => no filter in the loop (baseline, or --filter_in_loop False).
		# See collect_with_mask for where it is applied.
		self.safety_filter = None
		self._filter_log_ctr = 0

	def _barrier_shape_rewards(self, rewards, node_obs, adj, agent_id):
		"""Subtract the barrier proximity penalty from per-agent rewards.
		rewards: (n_rollout_threads, num_agents) as returned by env.step
		(i.e. BEFORE the [:, :, np.newaxis] expansion). Returns same shape.
		Uses the trainer's barrier (the same instance as the in-loop filter).
		Safe (h large positive) -> zero penalty; as h falls below the
		margin the penalty grows, hitting hardest as the agent nears h=0."""
		if not self._barrier_shape_on:
			return rewards
		nt, na = self.n_rollout_threads, self.num_agents
		no = np.concatenate(node_obs)          # (nt*na, n_nodes, node_feat)
		ad = np.concatenate(adj)               # (nt*na, n_nodes, n_nodes)
		ego = np.concatenate(agent_id).reshape(-1).astype(np.int64)  # (nt*na,)
		with torch.no_grad():
			self.trainer.barrier_net.eval()
			no_t = torch.as_tensor(no, dtype=torch.float32, device=self.device)
			ad_t = torch.as_tensor(ad, dtype=torch.float32, device=self.device)
			ego_t = torch.as_tensor(ego, device=self.device)
			h = self.trainer.barrier_net(no_t, ad_t)           # (nt*na, n_nodes)
			ar = torch.arange(h.shape[0], device=self.device)
			h_ego = h[ar, ego_t]                               # (nt*na,)
			pen = self.barrier_reward_coef * torch.relu(
				self.barrier_reward_margin - h_ego)                # (nt*na,)
			pen_np = pen.detach().cpu().numpy().reshape(nt, na)
			self._shape_log_ctr += 1
			if self._shape_log_ctr % 200 == 1:
				print(f"[barrier-shape] mean h_ego={float(h_ego.mean()):.3f} "
					f"mean pen={float(pen.mean()):.4f} "
					f"frac_penalised={float((pen > 0).float().mean()):.3f}")
		return rewards - pen_np

	def run(self):
		self.warmup()

		use_profiler = getattr(self.all_args, "use_profiler", False)
		if use_profiler:
			profiler = cProfile.Profile()
			profiler.enable()
			
		start = time.time()
		episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
		print("episodes", episodes)

		# This is where the episodes are actually run.
		for episode in range(episodes):
			episode_start = time.time()
			## increase fairness rewards mid episode
			if self.all_args.increase_fairness:
				if episode ==episodes/2:
					print("2 args check", self.all_args.fair_rew)
					self.all_args.fair_rew = 10
				if episode == episodes/2 +3:
					print("later args check", self.all_args.fair_rew)

			if self.use_linear_lr_decay:
				self.trainer.policy.lr_decay(episode, episodes)
			flag = 0
			# print("episode", episode)
			self.active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1),
									dtype=np.int32)
			# self.active_agents = np.ones((self.n_rollout_threads, self.num_agents, self.episode_length+1),
			# 						dtype=np.int32)


			for step in range(self.episode_length):
				# print("\nstep", step)
				# Sample actions
				if step == 0:
					# active_agents = None
					# active_mask = None
					# finished = None
					values, actions, action_log_probs, rnn_states, \
						rnn_states_critic, actions_env = self.collect(step)
					obs, agent_id, node_obs, adj, rewards, \
						dones, infos = self.envs.step(actions_env, episode)
					finished,finished_list = self.get_finished(dones)
					self.active_masks[dones] = np.zeros((((dones).astype(int)).sum(), 1), dtype=np.float32)

					dones_env = np.all(dones, axis=1)
					self.active_masks[dones_env] = np.ones((((dones_env).astype(int)).sum(), 
											self.num_agents, 1), dtype=np.float32)

					available_actions = np.ones((self.n_rollout_threads, self.num_agents, self.envs.action_space[0].n), dtype=np.float32)

					# Stage-3B: barrier reward shaping (no-op unless enabled)
					rewards = self._barrier_shape_rewards(rewards, node_obs, adj, agent_id)
					# # For no-Collab uncomment the line
					rewards = rewards[:,:, np.newaxis]
					data = (obs, agent_id, node_obs, adj, agent_id, rewards,
							dones, infos, values, actions, action_log_probs,
							rnn_states, rnn_states_critic, available_actions)

					# insert data into buffer
					self.insert(data)
				else:

					ret = []
					for e in range(self.n_rollout_threads):
						for a in range(self.all_args.num_agents):
							if self.active_masks[e, a,0]:
								ret.append((e, a, self.active_masks[e, a,0]))
					self.active_agents = ret

					values, actions, action_log_probs, rnn_states, \
						rnn_states_critic, actions_env, available_actions = self.collect_with_mask(step,self.active_agents,self.active_masks,finished)
	
					obs, agent_id, node_obs, adj, rewards, \
						dones, infos = self.envs.step(actions_env, episode)

					# Calculate the number of elements to update
					num_elements = np.sum(dones.astype(int))

					# Create an array of zeros with the correct shape
					zeros_array = np.zeros((num_elements, 1), dtype=np.float32)

					# Reshape dones to match the shape of self.active_masks
					reshaped_dones = dones[..., np.newaxis]

					if not reshaped_dones.all():
						self.active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1),
									dtype=np.int32)
					self.active_masks[reshaped_dones] = 0

					finished,finished_list = self.get_finished(dones)

					dones_env = np.all(dones, axis=1)
					self.active_masks[dones_env] = np.ones((((dones_env).astype(int)).sum(), 
											self.num_agents, 1), dtype=np.float32)

					# Stage-3B: barrier reward shaping (no-op unless enabled)
					rewards = self._barrier_shape_rewards(rewards, node_obs, adj, agent_id)
					# # For no-Collab uncomment the line
					rewards = rewards[:,:, np.newaxis]
					data = (obs, agent_id, node_obs, adj, agent_id, rewards,
							dones, infos, values, actions, action_log_probs,
							rnn_states, rnn_states_critic, available_actions)
					# insert data into buffer
					self.insert(data, active_agents=self.active_agents,active_masks=self.active_masks,finished=finished)

			# compute return and update network
			# rollout_end = time.time()
			self.compute()
			# compute_end = time.time()
			train_infos = self.train()
			# train_end = time.time()

			# print(f"[Episode {episode}] "
			#     f"Rollout: {rollout_end - episode_start:.3f}s | "
			#     f"Compute: {compute_end - rollout_end:.3f}s | "
			#     f"Train: {train_end - compute_end:.3f}s | "
			#     f"Total: {train_end - episode_start:.3f}s")

			
			# post process
			total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
			
			# save model
			if (episode % self.save_interval == 0 or episode == episodes - 1):
				self.save()

			# log information
			if episode % self.log_interval == 0:
				end = time.time()
				env_infos = self.process_infos(infos)
				avg_ep_rew = np.mean(self.buffer.rewards) * self.episode_length
				train_infos["average_episode_rewards"] = avg_ep_rew
				print(f"Average episode rewards is {avg_ep_rew:.3f} \t"
					f"Total timesteps: {total_num_steps} \t "
					f"Percentage complete {total_num_steps / self.num_env_steps * 100:.3f}")
				for agent_id in range(self.num_agents):
					str1 = f'agent{agent_id}/distance_mean'
					str2 = f'agent{agent_id}/distance_variance'
					str3 = f'agent{agent_id}/mean_variance'
					str4 = f'agent{agent_id}/dist_to_goal'
					str5 = f'agent{agent_id}/individual_rewards'
					str6 = f'agent{agent_id}/num_agent_collisions'
					print(str1, str2, str3)
					print(f"mean: {env_infos[str1][0]:.3f} \t"
						f"Var: {env_infos[str2][0]:.3f} \t "
						f"Mean/Var: {env_infos[str3][0]:.3f} \t "
						f"Dist2goal: {env_infos[str4][0]:.3f} \t "
						f"Rew: {env_infos[str5][0]:.3f} \t "
						f"Col: {env_infos[str6][0]:.3f} \t "
						f"Phase_reached: {env_infos['agent'+str(agent_id)+'/phase_reached'][0]:.3f} \t ")
				self.log_train(train_infos, total_num_steps)
				self.log_env(env_infos, total_num_steps)


			# eval
			if episode % self.eval_interval == 0 and self.use_eval:
				self.eval(total_num_steps)
			
		# ---- PROFILER CLEANUP ----
		if use_profiler:
			profiler.disable()
			s = io.StringIO()
			ps = pstats.Stats(profiler, stream=s).sort_stats("cumtime")
			ps.print_stats(30)
			print(s.getvalue())
		# ---------------------------




	def warmup(self):
		# reset env
		obs, agent_id, node_obs, adj = self.envs.reset()

		# replay buffer
		if self.use_centralized_V:
			# (n_rollout_threads, n_agents, feats) -> (n_rollout_threads, n_agents*feats)
			share_obs = obs.reshape(self.n_rollout_threads, -1)
			# (n_rollout_threads, n_agents*feats) -> (n_rollout_threads, n_agents, n_agents*feats)
			share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, 
																	axis=1)
			# (n_rollout_threads, n_agents, 1) -> (n_rollout_threads, n_agents*1)
			share_agent_id = agent_id.reshape(self.n_rollout_threads, -1)
			# (n_rollout_threads, n_agents*1) -> (n_rollout_threads, n_agents, n_agents*1)
			share_agent_id = np.expand_dims(share_agent_id, 
											1).repeat(self.num_agents, axis=1)
		else:
			share_obs = obs
			share_agent_id = agent_id

		self.buffer.share_obs[0] = share_obs.copy()
		self.buffer.obs[0] = obs.copy()
		self.buffer.node_obs[0] = node_obs.copy()
		self.buffer.adj[0] = adj.copy()
		self.buffer.agent_id[0] = agent_id.copy()
		self.buffer.share_agent_id[0] = share_agent_id.copy()


	def get_finished(self,dones):
		finished=[]
		f=[]
		bools=[]
		current_env=0
		for env in range(len(dones)) :
			if current_env != env:
				current_env = env
				finished.append(f)
				f=[]
			for agent in range(len(dones[env])):
				if dones[env][agent]==True:
					f.append(agent)
					bools.append(True)
					
				else:
					bools.append(False)
		finished.append(f)
		return finished,bools


	@torch.no_grad()
	def collect_with_mask(self, step:int,active_agents,active_masks,finished) -> Tuple[arr, arr, arr, arr, arr, arr, arr]:
		self.trainer.prep_rollout()
		flag = False
		### look and see who is active and force the avilable actions to be limited 
		all_actions=[]
		avail_actions_list=[]
		envs_aa=[]
		for env in range(self.n_rollout_threads): #len(active_mask)):
			avail_actions_list=[]
			for a in range(self.all_args.num_agents):
				# if active_mask[env][a]==True:
				
					if a in finished[env]:
						available_actions = np.zeros((self.envs.action_space[0].n))
						available_actions[int(self.envs.action_space[0].n/2)] = 1 ## TODO: Find a better representation for stop action
						flag= True
					else:
						available_actions=np.ones((self.envs.action_space[0].n))
						
					avail_actions_list.append(available_actions)
					
			envs_aa.append(avail_actions_list)

		aa= np.asarray(envs_aa)

		# ---- Stage-3B: ego-frame safety filter in the training rollout ----
		# Same shielded-RL setup as 3A (filter masks unsafe primitives during
		# training); 3B differs in that the policy also gets a reward-shaping
		# safety signal. Applied to ACTIVE agents only
		# (finished agents keep their stop-only mask). The least-unsafe fallback
		# guarantees every active row keeps >=1 primitive, so no all-zero masks.
		if self.safety_filter is not None:
			node_obs_s = np.concatenate(self.buffer.node_obs[step])
			adj_s      = np.concatenate(self.buffer.adj[step])
			obs_s      = np.concatenate(self.buffer.obs[step])
			agent_id_s = np.concatenate(self.buffer.agent_id[step])
			avail_f, no_safe = self.safety_filter.masks(node_obs_s, adj_s, obs_s, agent_id_s)
			avail_f = np.asarray(avail_f, dtype=np.float32).reshape(
				self.n_rollout_threads, self.num_agents, -1)
			for e in range(self.n_rollout_threads):
				for a in range(self.all_args.num_agents):
					if a not in finished[e]:
						aa[e, a] = avail_f[e, a]
			flag = True   # store the filtered availability in the buffer
			self._filter_log_ctr += 1
			if self._filter_log_ctr % 200 == 1:
				blocked = float((avail_f == 0).sum(axis=-1).mean())
				ns = float(np.asarray(no_safe).mean())
				print(f"[filter] active: mean blocked={blocked:.2f}/"
					f"{self.envs.action_space[0].n} no_safe_rate={ns:.3f}")

		value, action, action_log_prob, rnn_states, rnn_states_critic \
			= self.trainer.policy.get_actions(
						np.concatenate(self.buffer.share_obs[step]),
						np.concatenate(self.buffer.obs[step]),
						np.concatenate(self.buffer.node_obs[step]),
						np.concatenate(self.buffer.adj[step]),
						np.concatenate(self.buffer.agent_id[step]),
						np.concatenate(self.buffer.share_agent_id[step]),
						np.concatenate(self.buffer.rnn_states[step]),
						np.concatenate(self.buffer.rnn_states_critic[step]),
						np.concatenate(self.buffer.masks[step]),
						available_actions = np.reshape(aa, (self.all_args.num_agents*self.n_rollout_threads, self.envs.action_space[0].n), order='C'))
		values = np.array(np.split(_t2n(value), self.n_rollout_threads))
		actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
		action_log_probs = np.array(np.split(_t2n(action_log_prob), 
											self.n_rollout_threads))
		rnn_states = np.array(np.split(_t2n(rnn_states), 
								self.n_rollout_threads))
		rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), 
											self.n_rollout_threads))
		# rearrange action
		if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
			for i in range(self.envs.action_space[0].shape):
				uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 
															1)[actions[:, :, i]]
				if i == 0:
					actions_env = uc_actions_env
				else:
					actions_env = np.concatenate((actions_env, 
												uc_actions_env), axis=2)
		elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
			actions_env = np.squeeze(np.eye(
									self.envs.action_space[0].n)[actions], 2)
		else:
			raise NotImplementedError

		if flag:
			avail_actions = aa
		else:
			avail_actions_list=[]

			for env in range(len(active_masks)):
				aa=[]
				for a in range(len(active_masks[env])):
					available_actions=np.ones((self.envs.action_space[0].n))
					aa.append(available_actions)
				avail_actions_list.append(aa)

			
			avail_actions= np.asarray(avail_actions_list)

		return (values, actions, action_log_probs, rnn_states, 
				rnn_states_critic, actions_env, avail_actions)

	@torch.no_grad()
	def collect(self, step:int) -> Tuple[arr, arr, arr, arr, arr, arr]:
		self.trainer.prep_rollout()
		value, action, action_log_prob, rnn_states, rnn_states_critic \
			= self.trainer.policy.get_actions(
							np.concatenate(self.buffer.share_obs[step]),
							np.concatenate(self.buffer.obs[step]),
							np.concatenate(self.buffer.node_obs[step]),
							np.concatenate(self.buffer.adj[step]),
							np.concatenate(self.buffer.agent_id[step]),
							np.concatenate(self.buffer.share_agent_id[step]),
							np.concatenate(self.buffer.rnn_states[step]),
							np.concatenate(self.buffer.rnn_states_critic[step]),
							np.concatenate(self.buffer.masks[step]))
		# [self.envs, agents, dim]
		values = np.array(np.split(_t2n(value), self.n_rollout_threads))
		actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
		action_log_probs = np.array(np.split(_t2n(action_log_prob), 
											self.n_rollout_threads))
		rnn_states = np.array(np.split(_t2n(rnn_states), 
								self.n_rollout_threads))
		rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), 
											self.n_rollout_threads))
		# rearrange action
		if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
			for i in range(self.envs.action_space[0].shape):
				uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 
															1)[actions[:, :, i]]
				if i == 0:
					actions_env = uc_actions_env
				else:
					actions_env = np.concatenate((actions_env, 
												uc_actions_env), axis=2)
		elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
			actions_env = np.squeeze(np.eye(
									self.envs.action_space[0].n)[actions], 2)
		else:
			raise NotImplementedError

		return (values, actions, action_log_probs, rnn_states, 
				rnn_states_critic, actions_env)

	def insert(self, data,active_agents=None,active_masks = None, finished=None):
		obs, agent_id, node_obs, adj, agent_id, rewards, dones, \
			infos, values, actions, action_log_probs, \
			rnn_states, rnn_states_critic, available_actions = data

		dones_env = np.all(dones, axis=1)
		rnn_states[dones] = np.zeros(((dones).sum(),
												self.recurrent_N, 
												self.hidden_size), 
												dtype=np.float32)
		rnn_states_critic[dones] = np.zeros(((dones).sum(),
										*self.buffer.rnn_states_critic.shape[3:]), 
										dtype=np.float32)
		masks = np.ones((self.n_rollout_threads, 
						self.num_agents, 1), 
						dtype=np.float32)

		masks[dones] = np.zeros(((dones).sum(), 1), 
										dtype=np.float32)
		active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1),
							   dtype=np.float32)
		active_masks[dones] = np.zeros((((dones).astype(int)).sum(), 1), dtype=np.float32)
		active_masks[dones_env] = np.ones((((dones_env).astype(int)).sum(), 
								self.num_agents, 1), dtype=np.float32)


		# if centralized critic, then shared_obs is concatenation of obs from all agents
		if self.use_centralized_V:
			# TODO stack agent_id as well for agent specific information
			# (n_rollout_threads, n_agents, feats) -> (n_rollout_threads, n_agents*feats)
			share_obs = obs.reshape(self.n_rollout_threads, -1)
			# (n_rollout_threads, n_agents*feats) -> (n_rollout_threads, n_agents, n_agents*feats)
			share_obs = np.expand_dims(share_obs, 
										1).repeat(self.num_agents, axis=1)
			# (n_rollout_threads, n_agents, 1) -> (n_rollout_threads, n_agents*1)
			share_agent_id = agent_id.reshape(self.n_rollout_threads, -1)
			# (n_rollout_threads, n_agents*1) -> (n_rollout_threads, n_agents, n_agents*1)
			share_agent_id = np.expand_dims(share_agent_id, 
											1).repeat(self.num_agents, axis=1)
		else:
			share_obs = obs
			share_agent_id = agent_id
		self.buffer.insert(share_obs, obs, node_obs, adj, agent_id, share_agent_id, 
						rnn_states, rnn_states_critic, actions, action_log_probs, 
						values, rewards, masks,active_masks=active_masks,available_actions=available_actions)

	@torch.no_grad()
	def compute(self):
		"""Calculate returns for the collected data."""
		self.trainer.prep_rollout()
		next_values = self.trainer.policy.get_values(
							np.concatenate(self.buffer.share_obs[-1]),
							np.concatenate(self.buffer.node_obs[-1]),
							np.concatenate(self.buffer.adj[-1]),
							np.concatenate(self.buffer.share_agent_id[-1]),
							np.concatenate(self.buffer.rnn_states_critic[-1]),
							np.concatenate(self.buffer.masks[-1]))
		next_values = np.array(np.split(_t2n(next_values), 
								self.n_rollout_threads))
		self.buffer.compute_returns(next_values, self.trainer.value_normalizer)

	@torch.no_grad()
	def eval(self, total_num_steps:int):
		eval_episode_rewards = []
		eval_obs, eval_agent_id, eval_node_obs, eval_adj = self.eval_envs.reset()

		eval_rnn_states = np.zeros((self.n_eval_rollout_threads, 
									*self.buffer.rnn_states.shape[2:]), 
									dtype=np.float32)
		eval_masks = np.ones((self.n_eval_rollout_threads, 
								self.num_agents, 1), 
								dtype=np.float32)

		for eval_step in range(self.episode_length):
			self.trainer.prep_rollout()
			eval_action, eval_rnn_states = self.trainer.policy.act(
												np.concatenate(eval_obs),
												np.concatenate(eval_node_obs),
												np.concatenate(eval_adj),
												np.concatenate(eval_agent_id),
												np.concatenate(eval_rnn_states),
												np.concatenate(eval_masks),
												deterministic=True)
			eval_actions = np.array(np.split(_t2n(eval_action), 
											self.n_eval_rollout_threads))
			eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), 
											self.n_eval_rollout_threads))
			
			if self.eval_envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
				for i in range(self.eval_envs.action_space[0].shape):
					eval_uc_actions_env = np.eye(
								self.eval_envs.action_space[0].high[i] + 
														1)[eval_actions[:, :, i]]
					if i == 0:
						eval_actions_env = eval_uc_actions_env
					else:
						eval_actions_env = np.concatenate((eval_actions_env, 
															eval_uc_actions_env), 
															axis=2)
			elif self.eval_envs.action_space[0].__class__.__name__ == 'Discrete':
				eval_actions_env = np.squeeze(np.eye(
							self.eval_envs.action_space[0].n)[eval_actions], 2)
			else:
				raise NotImplementedError

			# Obser reward and next obs
			eval_obs, eval_agent_id, eval_node_obs, eval_adj, eval_rewards, \
				eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
			eval_episode_rewards.append(eval_rewards)
			eval_dones_env = np.all(eval_dones, axis=1)

			eval_rnn_states[eval_dones_env] = np.zeros((
													(eval_dones_env == True).sum(), 
													self.recurrent_N, 
													self.hidden_size), 
													dtype=np.float32)
			eval_masks = np.ones((self.n_eval_rollout_threads, 
								self.num_agents, 1), 
								dtype=np.float32)
			eval_masks[eval_dones_env] = np.zeros((
												(eval_dones_env == True).sum(), 1), 
												dtype=np.float32)

		eval_episode_rewards = np.array(eval_episode_rewards)
		eval_env_infos = {}
		eval_env_infos['eval_average_episode_rewards'] = np.sum(
												np.array(eval_episode_rewards), 
												axis=0)
		eval_average_episode_rewards = np.mean(
									eval_env_infos['eval_average_episode_rewards'])
		print("eval average episode rewards of agent: " + 
											str(eval_average_episode_rewards))
		self.log_env(eval_env_infos, total_num_steps)

	def save_images(self, img_list, filename):

		for i, img in enumerate(img_list):
			imageio.imwrite(filename + str(i) + '.png', img)
		# overlay all at alpha=0.5 for the white background
		# img = np.sum(np.array(img_list), axis=0)

	def get_agent_states(self, envs):
		states = {}
		agents = envs.envs[0].world.agents

		for i, agent in enumerate(agents):
			states[i] = agent.state.values.copy()

		return states

	@torch.no_grad()
	def render(self, get_metrics:bool=False):
		"""
			Visualize the env.
			get_metrics: bool (default=False)
				if True, just return the metrics of the env and don't render.
		"""
		envs = self.envs
		self.reset_number = 0
		all_frames = []
		total_dists_traveled, total_time_taken = [], []
		rewards_arr, success_rates_arr, num_collisions_arr, frac_episode_arr, fairness_param = [], [], [], [],[]
		dist_mean_arr, time_mean_arr = [],[]
		stddev_param = []
		dists_trav_list = np.zeros((self.num_agents))
		time_taken_list = np.zeros((self.num_agents))
		formation_success = []
		time_fairness, time_stddev_param, time_mean = [], [], []
		conformance_percentage_list = []
		delta_space_list = []
		spacing_violations_list = []
		throughput_list = []
		print("num_episodes: ", self.all_args.render_episodes)

		# Initialize evaluation metrics logger (only active if --eval_mode flag is set)
		metrics_logger = create_logger(self.all_args)
		metrics_logger.set_config(self.num_agents, self.all_args.world_size, self.episode_length)
		# num_total_episode = int(self.all_args.num_env_steps) // self.all_args.episode_length // self.all_args.n_rollout_threads

		obs, agent_id, node_obs, adj = envs.reset(self.all_args.render_episodes)
		# === safety metrics (added) — resolve the scenario once for the
		# in/outside-corridor split (side-effect-free is_in_tube query). ===
		self.eval_scen = None
		if getattr(self, "safety_metrics", None) is not None:
			import onpolicy.algorithms.utils.eval_metrics as _em
			self.eval_scen = _em.get_scenario(envs)
		# === end safety metrics ===
		with open(str(self.all_args.model_dir)+'/'+str(self.all_args.model_name)+'_'+str(self.all_args.formation_type)+'_results_collect_oct.csv', 'a', newline="") as f_traj:
			# create the csv writer
			writer = csv.writer(f_traj)

		# bluesky = BlueSkyBridge()
		# bluesky.start()

		# # draw corridor once
		# tube_params = envs.envs[0].world.tube_params
		# bluesky.draw_corridor(tube_params)
		for episode in range(self.all_args.render_episodes):
			print(f"Episode {episode+1}/{self.all_args.render_episodes}")
			# Track exit times for throughput calculation
			agent_exit_times = [-1.0] * self.num_agents  # -1 = not exited yet

			# Trajectory logging (if enabled)
			if self.all_args.save_trajectories:
				episode_positions = []  # List of (num_agents, 2) arrays per timestep
				episode_velocities = []  # List of (num_agents,) arrays per timestep
				episode_headings = []  # List of (num_agents,) arrays per timestep
				episode_phases = []  # List of (num_agents,) arrays per timestep
				episode_tubes = []  # List of (num_agents,) arrays per timestep

			# if not get_metrics:
			# 	if self.all_args.save_gifs:
			# 		image = envs.render('rgb_array')[0][0]
			# 		all_frames.append(image)
			# 	else:
			# 		envs.render('human')

			rnn_states = np.zeros((self.n_rollout_threads, 
									self.num_agents, 
									self.recurrent_N, 
									self.hidden_size), 
									dtype=np.float32)
			# Separate RNN states for slow policy (if dual-policy mode)
			if self.policy_slow is not None:
				rnn_states_slow = np.zeros((self.n_rollout_threads,
											self.num_agents,
											self.recurrent_N,
											self.hidden_size),
											dtype=np.float32)
			masks = np.ones((self.n_rollout_threads, 
							self.num_agents, 1), 
							dtype=np.float32)
			available_actions = np.ones((self.num_agents, self.envs.action_space[0].n), 
										dtype=np.float32)
			episode_rewards = []
			# === safety metrics (added) — start this episode's severity accumulator
			if getattr(self, "safety_metrics", None) is not None:
				self.safety_metrics.begin_episode()
			# === end safety metrics ===

			# === filter trace (diagnostic) — set FILTER_TRACE=1 to log in_tube vs conflict.
			# Writes filter_traces/<tag>_<scenario>_N<n>_seed<s>_ep<episode>.csv (repo
			# root; <tag> = the run's eval tag, so parallel runs never clobber each
			# other); off by default. Read with analyse_traces.py. ===
			_trace_on = bool(os.environ.get("FILTER_TRACE") or os.environ.get("CBF_TRACE"))   # old name too
			if _trace_on:
				os.makedirs("filter_traces", exist_ok=True)
				_ttag = getattr(self.all_args, "run_stage", None) or getattr(self.all_args, "eval_tag", "eval")
				_trace_f = open(f"filter_traces/{_ttag}_{self.all_args.scenario_name}_N{self.num_agents}"
					f"_seed{int(self.all_args.seed)}_ep{episode}.csv", "w", newline="")
				_trace_w = csv.writer(_trace_f)
				_trace_w.writerow(["ep", "step", "agent", "x", "y", "theta", "speed",
					"current_tube", "s_along", "in_tube", "min_sep", "los",
					"leader_id", "leader_dist", "heading_diff",
					"lat", "half_width", "L", "phase_reached", "status", "n_tubes"])
			# === end filter trace init ===

			for step in range(self.episode_length):
				# print("\nstep",step)
				# input("Press Enter to continue...")
				calc_start = time.time()
				# === filter trace (diagnostic) — one row per agent this step ===
				if _trace_on:
					_filter_trace_rows(envs.envs[0].world, self.eval_scen, episode, step, _trace_w)
					_trace_f.flush()
				# === end filter trace ===

				zero_masks = masks[0] == 0
				if 	not zero_masks.all():
					available_actions = np.ones((self.num_agents, self.envs.action_space[0].n), 
										dtype=np.float32)
				# Broadcast the boolean mask to match the shape of available_actions
				broadcasted_zero_masks = np.broadcast_to(zero_masks, available_actions.shape)
				# TODO: This is a hack to make only the stop action available when the agent is done
				stop_mask = np.zeros(self.envs.action_space[0].n)
				stop_mask[int(self.envs.action_space[0].n/2)] = 1
				available_actions[zero_masks[:,0]] = stop_mask

				# --- Dual-policy action selection ---
				if self.policy_slow is not None and len(self.slow_agent_ids) > 0:
					# Build index masks for fast vs slow agents
					fast_ids = sorted(set(range(self.num_agents)) - self.slow_agent_ids)
					slow_ids = sorted(self.slow_agent_ids)

					# Flatten obs for all agents: (n_rollout_threads, n_agents, ...) -> (n_agents, ...)
					all_obs = np.concatenate(obs)           # (n_agents, obs_dim)
					all_node_obs = np.concatenate(node_obs) # (n_agents, n_nodes, node_feat)
					all_adj = np.concatenate(adj)           # (n_agents, n_nodes, n_nodes)
					all_agent_id = np.concatenate(agent_id) # (n_agents, 1)
					all_rnn = np.concatenate(rnn_states)    # (n_agents, recN, hid)
					all_rnn_slow = np.concatenate(rnn_states_slow)
					all_masks = np.concatenate(masks)       # (n_agents, 1)

					# Pre-allocate merged outputs
					n_act = self.envs.action_space[0].n
					merged_actions = np.zeros((self.num_agents, 1), dtype=np.int64)
					merged_rnn = np.zeros_like(all_rnn)
					merged_rnn_slow = np.zeros_like(all_rnn_slow)

					# --- Fast agents through primary policy ---
					if len(fast_ids) > 0:
						self.trainer.prep_rollout()
						fast_action, fast_rnn_out = self.trainer.policy.act(
							all_obs[fast_ids],
							all_node_obs[fast_ids],
							all_adj[fast_ids],
							all_agent_id[fast_ids],
							all_rnn[fast_ids],
							all_masks[fast_ids],
							available_actions=available_actions[fast_ids],
							deterministic=True)
						fast_action_np = _t2n(fast_action)
						fast_rnn_np = _t2n(fast_rnn_out)
						for i, aid in enumerate(fast_ids):
							merged_actions[aid] = fast_action_np[i]
							merged_rnn[aid] = fast_rnn_np[i]

					# --- Slow agents through slow policy ---
					if len(slow_ids) > 0:
						self.policy_slow.actor.eval()
						with torch.no_grad():
							slow_action, slow_rnn_out = self.policy_slow.act(
								all_obs[slow_ids],
								all_node_obs[slow_ids],
								all_adj[slow_ids],
								all_agent_id[slow_ids],
								all_rnn_slow[slow_ids],
								all_masks[slow_ids],
								available_actions=available_actions[slow_ids],
								deterministic=True)
						slow_action_np = _t2n(slow_action)
						slow_rnn_np = _t2n(slow_rnn_out)
						for i, aid in enumerate(slow_ids):
							merged_actions[aid] = slow_action_np[i]
							merged_rnn_slow[aid] = slow_rnn_np[i]

					# Reshape back to (n_rollout_threads, n_agents, ...)
					actions = merged_actions.reshape(self.n_rollout_threads, self.num_agents, -1)
					rnn_states = merged_rnn.reshape(self.n_rollout_threads, self.num_agents,
													self.recurrent_N, self.hidden_size)
					rnn_states_slow = merged_rnn_slow.reshape(self.n_rollout_threads, self.num_agents,
															self.recurrent_N, self.hidden_size)
				else:
					# --- Single-policy (original path) ---
					self.trainer.prep_rollout()
					# === evaluation filter (added) — mask unsafe primitives before the
					# policy acts. Runs ONLY when a world-frame filter is attached
					# (eval_mpe.py sets self.eval_filter for filtered runs); with
					# no filter this block is skipped entirely, so the baseline is
					# byte-identical to the original. ===
					if getattr(self, "eval_filter", None) is not None:
						_wa = envs.envs[0].world.agents
						_wstate = np.array(
							[[a.state.p_pos[0], a.state.p_pos[1],
							  float(a.state.theta), float(a.state.speed)] for a in _wa],
							dtype=np.float32)[None]                      # (1, na, 4)
						_scen = getattr(self, "eval_scen", None)
						_world_f = envs.envs[0].world
						# [ES] added: imperfect sensing (robustness test; off unless its flags are set)
						_wtrue = None
						_sensing = getattr(self, "sensing_model", None)
						_shared = (getattr(_world_f, "_sensed_state", None)
								   if getattr(self, "policy_sensing", None) is not None else None)
						if _sensing is not None or _shared is not None:
							from onpolicy.algorithms.utils.sensing_model import SensedWorld as _SensedWorld
							_wtrue = _wstate
							_wstate = (np.asarray(_shared, dtype=np.float32)[None] if _shared is not None
									   else _sensing.apply(_wtrue[0], parked=np.array(
										   [bool(getattr(_a, "status", False)) for _a in _world_f.agents]))[None])
							_world_f = _SensedWorld(_world_f, _wstate[0])
						# per-agent in-corridor flag for the junction gap guard (uses the
						# scenario's own is_in_tube -- the SAME test as the in/out metric).
						_win_tube = None
						try:
							import onpolicy.algorithms.utils.eval_metrics as _em
							_inc = _em.in_corridor_flags(_scen, _world_f, _wa)
							if _inc is not None:
								_win_tube = np.asarray(_inc, dtype=bool)[None]   # (1, na)
						except Exception:
							_win_tube = None
						# [ES] added: route polylines, only for the "route" neighbour model
						_routes = None
						_nm = getattr(self.eval_filter, "neighbour_model", "")
						if _nm == "route":
							from onpolicy.algorithms.utils.safety_filter import route_paths as _route_paths
							_routes = [_route_paths(_scen, _world_f)]
						elif _nm == "route_map":
							from onpolicy.algorithms.utils.safety_filter import route_paths_map as _route_paths_map
							_routes = [_route_paths_map(_scen, _world_f)]
						_mask, _no_safe = self.eval_filter.masks_for_threads(
							np.concatenate(node_obs)[None],
							np.concatenate(adj)[None], _wstate,
							agent_in_tube=_win_tube,
							agent_active=np.array([not bool(a.status) for a in _wa], dtype=bool)[None],
							agent_routes=_routes, true_world_states=_wtrue)
						_combined = available_actions * _mask[0]          # (na, n_act)
						_empty = _combined.sum(axis=-1) == 0
						_combined[_empty] = available_actions[_empty]     # never all-zero
						# [ES] 28 Nov (round 3): --filter_log_interventions counts how often the filter overrides the
						# policy: the move the policy would pick WITHOUT the filter (deterministic, same inputs;
						# the returned recurrent state is discarded, so the run itself is unchanged) is blocked.
						# Active aircraft only. Off by default.
						if getattr(self.all_args, "filter_log_interventions", False) and \
								getattr(self, "safety_metrics", None) is not None:
							_pref, _ = self.trainer.policy.act(
								np.concatenate(obs), np.concatenate(node_obs), np.concatenate(adj),
								np.concatenate(agent_id), np.concatenate(rnn_states), np.concatenate(masks),
								available_actions=available_actions, deterministic=True)
							_pref = _t2n(_pref).reshape(-1).astype(int)
							_act_on = np.array([not bool(a.status) for a in _wa], dtype=bool)
							_hit = _combined[np.arange(len(_pref)), _pref] == 0
							self.safety_metrics.intervention_step(int((_hit & _act_on).sum()), int(_act_on.sum()))
						available_actions = _combined
						if getattr(self, "safety_metrics", None) is not None:
							self.safety_metrics.filter_step(int(_no_safe[0].sum()),
								int((_mask[0] == 0).sum()), self.num_agents)
					# === end evaluation filter ===
					action, rnn_states = self.trainer.policy.act(
														np.concatenate(obs),
														np.concatenate(node_obs),
														np.concatenate(adj),
														np.concatenate(agent_id),
														np.concatenate(rnn_states),
														np.concatenate(masks),
														available_actions = available_actions,
														deterministic=True)
					actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
					rnn_states = np.array(np.split(_t2n(rnn_states), 
										self.n_rollout_threads))

				if envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
					for i in range(envs.action_space[0].shape):
						uc_actions_env = np.eye(
								envs.action_space[0].high[i]+1)[actions[:, :, i]]
						if i == 0:
							actions_env = uc_actions_env
						else:
							actions_env = np.concatenate((actions_env, 
														uc_actions_env), 
														axis=2)
				elif envs.action_space[0].__class__.__name__ == 'Discrete':
					actions_env = np.squeeze(np.eye(
											envs.action_space[0].n)[actions], 2)
				else:
					raise NotImplementedError

				# Obser reward and next obs
				obs, agent_id, node_obs, adj, \
					rewards,dones, infos, reset_count = envs.step(actions_env)
				# # --- BlueSky live visualization ---
				# agent_states = self.get_agent_states(envs)
				# bluesky.update(agent_states)
				episode_rewards.append(rewards)

				# === safety metrics (added, read-only) — accumulate separation
				# severity from the POST-step world positions. Observes world state
				# only; never touches policy/env/RNG, so it cannot change any existing
				# metric. Skipped entirely when no collector is attached. ===
				if getattr(self, "safety_metrics", None) is not None:
					self.safety_metrics.step(envs.envs[0].world.agents,
						getattr(self, "eval_scen", None), envs.envs[0].world)
				# === end safety metrics ===

				# Track exit times for agents that just completed (for throughput)
				current_time = step * self.dt  # dt = 0.1 seconds per step
				for agent_idx in range(self.num_agents):
					if dones[0][agent_idx] and agent_exit_times[agent_idx] < 0:
						agent_exit_times[agent_idx] = current_time

				# Collect trajectory data (if enabled)
				if self.all_args.save_trajectories:
					world = envs.envs[0].world

					# Collect positions (x, y)
					positions = np.array([agent.state.p_pos for agent in world.agents])
					episode_positions.append(positions)

					# Collect velocities (speed magnitude)
					velocities = np.array([agent.state.speed for agent in world.agents])
					# print("velocities", velocities, "in knots", velocities /(0.514444  * 0.001 ))
					episode_velocities.append(velocities)

					# Collect headings (theta)
					headings = np.array([agent.state.theta for agent in world.agents])
					episode_headings.append(headings)

					# Collect phases from env_infos (Phase_reached is in info_callback)
					# Get processed env_infos
					env_infos = self.process_infos(infos)
					phases = []
					for agent_idx in range(self.num_agents):
						phase_key = f'agent{agent_idx}/Phase_reached'
						if phase_key in env_infos:
							phases.append(env_infos[phase_key][0])
						else:
							phases.append(0)
					episode_phases.append(np.array(phases))

					# Current tube index - not readily available, so skip
					episode_tubes.append(np.zeros(self.num_agents))

				dones_env = np.all(dones)
				rnn_states[dones == True] = np.zeros(((dones == True).sum(), 
													self.recurrent_N, 
													self.hidden_size), 
													dtype=np.float32)
				if self.policy_slow is not None:
					rnn_states_slow[dones == True] = np.zeros(((dones == True).sum(),
															self.recurrent_N,
															self.hidden_size),
															dtype=np.float32)
				masks = np.ones((self.n_rollout_threads, 
								self.num_agents, 1), 
								dtype=np.float32)
				
				masks[dones == True] = np.zeros(((dones == True).sum(), 1), 
												dtype=np.float32)
				dones_env = np.all(dones, axis=1)
				masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)
				if not get_metrics:
					if self.all_args.save_gifs:
						image = envs.render('rgb_array')[0][0]
						all_frames.append(image)
						calc_end = time.time()
						elapsed = calc_end - calc_start
						if elapsed < self.all_args.ifi:
							time.sleep(self.all_args.ifi - elapsed)
					else:
						envs.render('human')


				self.reset_number += reset_count
				if reset_count > 0:
					break
				if self.reset_number == self.all_args.render_episodes :
					break

				# input("Step: {}, Press Enter to continue...".format(step))
				# print("\n\n")
			env_infos = self.process_infos(infos)
			# print('_'*2)
			num_collisions = self.get_collisions(env_infos)
			frac, success,time_taken = self.get_fraction_episodes(env_infos)
			if np.any(frac==1):
				frac_max = 1.0
			else:
				frac_max = np.max(frac)
			rewards_arr.append(np.mean(np.sum(np.array(episode_rewards), axis=0)))
			frac_episode_arr.append(frac_max)
			success_rates_arr.append(success)
			num_collisions_arr.append(num_collisions)
			fairness_metric = self.get_fairness_metric(env_infos)
			stddev_metric = self.get_dist_std(env_infos)

			fairness_param.append(fairness_metric[-1])


			stddev_param.append(1.0/(stddev_metric[-1]+0.0001))

			dist_mean = self.get_dist_mean(env_infos)
			dist_mean_arr.append(dist_mean[-1])
			time_mean = self.get_time_mean(env_infos)
			time_mean_arr.append(time_mean[-1])
	
			dists_traveled = self.get_dists_traveled(env_infos)
			dists_trav_list +=dists_traveled

			time_taken_list +=time_taken[-1]

			total_dists_traveled.append(np.sum(dists_traveled))
			total_time_taken.append((time_taken[-1]))

			time_fairness_metric = self.get_time_fairness(env_infos)
			time_stddev_metric = self.get_time_std(env_infos)
			time_fairness.append(time_fairness_metric[-1])
			time_stddev_param.append(1.0/(time_stddev_metric[-1]+0.0001))


			conformance_percentage = self.get_conformation_percentages(env_infos)
			# print("conformance_percentage", conformance_percentage)
			conformance_percentage_list.append(np.mean(conformance_percentage))
			# print("conformance_percentage_list", conformance_percentage_list)

			delta_space = self.get_delta_spacing(env_infos)
			# print("delta_space", delta_space)
			delta_space_list.append(np.mean(delta_space))

			spacing_violations = self.get_spacing_violations(env_infos)
			# print("spacing_violations", spacing_violations)
			spacing_violations_list.append(np.mean(spacing_violations))

			# Compute throughput (agents per minute)
			episode_time = total_time_taken[-1] if len(total_time_taken) > 0 else self.episode_length
			print(f" total_time_taken[-1]: { total_time_taken[-1]:.2f} seconds")
			successful_exits = [t for t in agent_exit_times if t >= 0]
			print(f"Successful exits: {len(successful_exits)}/{self.num_agents} in {episode_time:.2f} seconds")	
			throughput = len(successful_exits) / (episode_time / 60.0) if episode_time > 0 else 0.0
			print(f"Episode {episode+1}/{self.all_args.render_episodes} - Throughput: {throughput:.2f} agents/minute")
			throughput_list.append(throughput)
			# === safety metrics (added) — hand this episode's ORIGINAL metrics to
			# the collector (which pairs them with its own severity geometry). The
			# collector only READS these; the values above are unchanged. ===
			if getattr(self, "safety_metrics", None) is not None:
				self.safety_metrics.end_episode(num_collisions, success,
					conformance_percentage, spacing_violations,
					throughput, episode_time)
				_cf = self.safety_metrics.closest["all"][-1]
				print(f"  [eval] ep {episode+1}: collisions={num_collisions:.1f}  "
					f"success={np.mean(success)*100:.1f}%  "
					f"min_sep={_cf:.3f}km")
			# === end safety metrics ===
			# Log episode metrics (only active if --eval_mode flag is set)
			# Note: conformance_percentage from env tracks violations, so invert to get actual conformance
			violation_pct = np.mean(conformance_percentage) if len(conformance_percentage) > 0 else 0.0
			actual_conformance_pct = 100.0 - (violation_pct * 100.0)  # Now higher % = better

			metrics_logger.log_episode(
				conformance_pct=actual_conformance_pct,
				success_rate=np.mean(success) * 100.0,
				completion_time=episode_time,
				delta_d=np.mean(delta_space) if len(delta_space) > 0 else 0.0,
				spacing_violations=np.mean(spacing_violations) * 100.0 if len(spacing_violations) > 0 else 0.0,
				throughput=throughput
			)

			# Save trajectory data (if enabled)
			if self.all_args.save_trajectories:
				run_type = 'heterogeneous' if getattr(self.all_args, 'heterogeneous_speeds', False) else 'homogeneous'
				trajectory_filename = f'trajectory_{self.num_agents}agents_{run_type}_episode_{episode}.npz'
				trajectory_file = os.path.join(self.all_args.eval_output_dir, trajectory_filename)

				# Extract corridor geometries from world
				world = envs.envs[0].world
				num_corridors = len(world.tube_params)
				corridor_data = []
				for tube_params in world.tube_params:
					corridor_data.append({
						'entrance': tube_params['entrance'],
						'exit': tube_params['exit'],
						'width': tube_params['width'],
						'half_width': tube_params['half_width'],
						'n_vec': tube_params['n']  # perpendicular direction
					})

				np.savez_compressed(
					trajectory_file,
					positions=np.array(episode_positions),  # (num_steps, num_agents, 2)
					velocities=np.array(episode_velocities),  # (num_steps, num_agents)
					headings=np.array(episode_headings),  # (num_steps, num_agents)
					phases=np.array(episode_phases),  # (num_steps, num_agents)
					tubes=np.array(episode_tubes),  # (num_steps, num_agents)
					dt=self.dt,  # timestep duration
					num_agents=self.num_agents,
					episode_length=step+1,  # actual steps taken
					agent_exit_times=agent_exit_times,  # when each agent exited
					num_corridors=num_corridors,
					corridor_entrances=np.array([c['entrance'] for c in corridor_data]),
					corridor_exits=np.array([c['exit'] for c in corridor_data]),
					corridor_widths=np.array([c['width'] for c in corridor_data]),
					corridor_n_vecs=np.array([c['n_vec'] for c in corridor_data])
				)
				print(f"Saved trajectory data to {trajectory_file}")

			# write a row to the csv file
			csv_data1 = [self.num_obstacles, 
						self.num_agents,
						self.all_args.world_size,
						self.episode_length,
						self.all_args.render_episodes,
						self.reset_number, 
						step, 
						fairness_metric[-1],
						np.mean(success),
						frac_max,
						total_dists_traveled[-1],
						total_time_taken[-1],
					]
			# with open(str(self.all_args.model_dir)+'/'+str(self.all_args.model_name)+'_'+str(self.all_args.formation_type)+'_fairness.csv', 'a', newline="") as f1:
			# 	# create the csv writer
			# 	writer = csv.writer(f1)
			# 	writer.writerow(csv_data1)
			# RESET HERE
			obs, agent_id, node_obs, adj = envs.reset(self.all_args.render_episodes)
		# Calculate the statistics for the box whisker plot
		fair_minimum = np.min(fairness_param)
		fair_0_1_quantile = np.percentile(fairness_param, 10)
		fair_median = np.median(fairness_param)
		fair_0_9_quantile = np.percentile(fairness_param, 90)
		fair_maximum = np.max(fairness_param)
		fair_mean = np.mean(fairness_param)

		## calculate the statistics for the box whisker plot for stddev_param
		stddev_minimum = np.min(stddev_param)
		stddev_0_1_quantile = np.percentile(stddev_param, 10)
		stddev_median = np.median(stddev_param)
		stddev_0_9_quantile = np.percentile(stddev_param, 90)
		stddev_maximum = np.max(stddev_param)
		stddev_mean = np.mean(stddev_param)


		time_fair_minimum = np.min(time_fairness)
		time_fair_0_1_quantile = np.percentile(time_fairness, 10)
		time_fair_median = np.median(time_fairness)
		time_fair_0_9_quantile = np.percentile(time_fairness, 90)
		time_fair_maximum = np.max(time_fairness)
		time_fair_mean = np.mean(time_fairness)

		## calculate the statistics for the box whisker plot for time_stddev_param
		time_stddev_minimum = np.min(time_stddev_param)
		time_stddev_0_1_quantile = np.percentile(time_stddev_param, 10)
		time_stddev_median = np.median(time_stddev_param)
		time_stddev_0_9_quantile = np.percentile(time_stddev_param, 90)
		time_stddev_maximum = np.max(time_stddev_param)
		time_stddev_mean = np.mean(time_stddev_param)


		# calculate statistics for dist_mean_arr
		dist_mean_minimum = np.min(dist_mean_arr)
		dist_mean_0_1_quantile = np.percentile(dist_mean_arr, 10)
		dist_mean_median = np.median(dist_mean_arr)
		dist_mean_0_9_quantile = np.percentile(dist_mean_arr, 90)
		dist_mean_maximum = np.max(dist_mean_arr)
		dist_mean_mean = np.mean(dist_mean_arr)


		# calculate statistics for time_mean_arr
		# time_mean_minimum = np.min(time_mean_arr)
		# time_mean_0_1_quantile = np.percentile(time_mean_arr, 10)
		# time_mean_median = np.median(time_mean_arr)
		# time_mean_0_9_quantile = np.percentile(time_mean_arr, 90)
		# time_mean_maximum = np.max(time_mean_arr)
		# time_mean_mean = np.mean(time_mean_arr)

		# Convert boolean array to integers
		# success_rates_arr = success_rates_arr.astype(int)
		# success_rates_arr = [int(value) for value in success_rates_arr]
		# calculate statistics for success rates
		success_rates_minimum = np.min(success_rates_arr)
		# success_rates_0_1_quantile = np.percentile(success_rates_arr, 10)
		success_rates_median = np.median(success_rates_arr)
		success_rates_0_9_quantile = np.percentile(success_rates_arr, 90)
		success_rates_maximum = np.max(success_rates_arr)
		success_rates_mean = np.mean(success_rates_arr)

		total_dists_traveled_median = np.median(total_dists_traveled)
		total_dists_traveled_mean = np.mean(total_dists_traveled)
		total_dists_traveled_0_1_quantile = np.percentile(total_dists_traveled, 10)
		total_dists_traveled_0_9_quantile = np.percentile(total_dists_traveled, 90)
		total_dists_traveled_min = np.min(total_dists_traveled)
		total_dists_traveled_max = np.max(total_dists_traveled)

		total_time_taken_median = np.median(total_time_taken)
		total_time_taken_mean = np.mean(total_time_taken)
		total_time_taken_0_1_quantile = np.percentile(total_time_taken, 10)
		total_time_taken_0_9_quantile = np.percentile(total_time_taken, 90)
		total_time_taken_min = np.min(total_time_taken)
		total_time_taken_max = np.max(total_time_taken)		

		conformance_percentage_minimum = np.min(conformance_percentage_list)
		conformance_percentage_0_1_quantile = np.percentile(conformance_percentage_list, 10)
		conformance_percentage_median = np.median(conformance_percentage_list)
		conformance_percentage_0_9_quantile = np.percentile(conformance_percentage_list, 90)
		conformance_percentage_maximum = np.max(conformance_percentage_list)
		conformance_percentage_mean = np.mean(conformance_percentage_list)
		conformance_percentage_std = np.std(conformance_percentage_list)
		
		delta_space_minimum = np.min(delta_space_list)
		delta_space_0_1_quantile = np.percentile(delta_space_list, 10)
		delta_space_median = np.median(delta_space_list)
		delta_space_0_9_quantile = np.percentile(delta_space_list, 90)
		delta_space_maximum = np.max(delta_space_list)
		delta_space_mean = np.mean(delta_space_list)
		delta_space_std = np.std(delta_space_list)


		spacing_violations_minimum = np.min(spacing_violations_list)
		spacing_violations_0_1_quantile = np.percentile(spacing_violations_list, 10)
		spacing_violations_median = np.median(spacing_violations_list)
		spacing_violations_0_9_quantile = np.percentile(spacing_violations_list, 90)
		spacing_violations_maximum = np.max(spacing_violations_list)
		spacing_violations_mean = np.mean(spacing_violations_list)
		spacing_violations_std = np.std(spacing_violations_list)


		throughput_min = np.min(throughput_list)
		throughput_max = np.max(throughput_list)
		throughput_mean = np.mean(throughput_list)
		throughput_median = np.median(throughput_list)
		throughput_std = np.std(throughput_list),

		np.set_printoptions(linewidth=400)
		print("Rewards", np.mean(rewards_arr))
		print("Frac of episode", np.mean(frac_episode_arr))

		# report the success rates statistics
		print("Success rates mean", success_rates_mean)
		print("Success rates median",success_rates_median)
		# print("Success rates minimum", success_rates_minimum)
		# print("Success rates 0.1 quantile", success_rates_0_1_quantile)
		# print("Success rates 0.9 quantile", success_rates_0_9_quantile)
		# print("Success rates maximum", success_rates_maximum)

		print("Num collisions", np.mean(num_collisions_arr))
		# print("Fairness Median", fair_median)
		# print("Fairness Mean", fair_mean)
		# # Print the values
		# print("Fair Minimum:", fair_minimum)
		# print("Fair 0_1 Quantile:", fair_0_1_quantile)
		# print("Fair Median:", fair_median)
		# print("Fair 0.9 Quantile:", fair_0_9_quantile)
		# print("Fair Maximum:", fair_maximum)

		# print("Stddev Minimum:", stddev_minimum)
		# print("Stddev 0_1 Quantile:", stddev_0_1_quantile)
		# print("Stddev Median:", stddev_median)
		# print("Stddev 0.9 Quantile:", stddev_0_9_quantile)
		# print("Stddev Maximum:", stddev_maximum)
		# print("Stddev Mean:", stddev_mean)
		# print("Dists traveled", dists_trav_list)
		# print("Time taken", time_taken_list)


		# # print time fairness and time stddev
		# print("Time Fair Minimum:", time_fair_minimum)
		# print("Time Fair 0.1 Quantile:", time_fair_0_1_quantile)
		# print("Time Fair Median:", time_fair_median)
		# print("Time Fair 0.9 Quantile:", time_fair_0_9_quantile)
		# print("Time Fair Maximum:", time_fair_maximum)
		# print("Time Fair Mean:", time_fair_mean)

		# print("Time Stddev Minimum:", time_stddev_minimum)
		# print("Time Stddev 0.1 Quartile:", time_stddev_0_1_quantile)
		# print("Time Stddev Median:", time_stddev_median)
		# print("Time Stddev 0.9 Quartile:", time_stddev_0_9_quantile)
		# print("Time Stddev Maximum:", time_stddev_maximum)
		# print("Time Stddev Mean:", time_stddev_mean)

		# # print dist mean and time mean
		# print("Dist Mean Minimum:", dist_mean_minimum)
		# print("Dist Mean 0.1 Quartile:", dist_mean_0_1_quantile)
		# print("Dist Mean Median:", dist_mean_median)
		# print("Dist Mean 0.9 Quartile:", dist_mean_0_9_quantile)
		# print("Dist Mean Maximum:", dist_mean_maximum)
		# print("Dist Mean Mean:", dist_mean_mean)

		# print("Time Mean Minimum:", time_mean_minimum)
		# print("Time Mean 0.1 Quartile:", time_mean_0_1_quantile)
		# print("Time Mean Median:", time_mean_median)
		# print("Time Mean 0.9 Quartile:", time_mean_0_9_quantile)
		# print("Time Mean Maximum:", time_mean_maximum)
		# print("Time Mean Mean:", time_mean_mean)

		print("Total Dists Traveled Median:", total_dists_traveled_median)
		print("Total Time Taken Median:", total_time_taken_median)

		# raw = violation fraction (steps an agent left the corridor after entering).
		# Paper C% = 1 - violation, higher is better.
		print("Conformance_percentage Mean (violation frac, raw):", conformance_percentage_mean)
		print("Conformance_percentage median (violation frac, raw):", conformance_percentage_median)
		print("Conformance C%% Mean (higher=better):  %.2f%%" % ((1.0 - conformance_percentage_mean) * 100.0))
		print("Conformance C%% median (higher=better): %.2f%%" % ((1.0 - conformance_percentage_median) * 100.0))

		print("Delta_space Mean:", delta_space_mean)
		print("Delta_space median:", delta_space_median)


		print("Spacing violations Mean:", spacing_violations_mean)
		print("Spacing violations median:", spacing_violations_median)

		# === safety metrics (added) — print + save the full severity summary
		# (collisions/success/conformance above are the ORIGINAL's, unchanged). ===
		if getattr(self, "safety_metrics", None) is not None:
			self.safety_metrics.finalize(self.all_args)
		# === end safety metrics ===

		rewards_mean = np.mean(rewards_arr)

		# csv_data = [
		# 	self.num_obstacles, 
		# 	self.num_agents,
		# 	self.all_args.world_size,
		# 	self.episode_length,
		# 	self.all_args.render_episodes,
		# 	fair_mean,  # Add mean value for fairness_param
		# 	fair_minimum,  # Add minimum value for fairness_param
		# 	fair_0_1_quantile,  # Add first quartile value for fairness_param
		# 	fair_median,  # Add median value for fairness_param
		# 	fair_0_9_quantile,  # Add third quartile value for fairness_param
		# 	fair_maximum,  # Add maximum value for fairness_param
		# 	stddev_mean,  # Add mean value for stddev_param
		# 	stddev_minimum,  # Add minimum value for stddev_param
		# 	stddev_0_1_quantile,  # Add first quartile value for stddev_param
		# 	stddev_median,  # Add median value for stddev_param
		# 	stddev_0_9_quantile,  # Add third quartile value for stddev_param
		# 	stddev_maximum,  # Add maximum value for stddev_param
		# 	np.mean(frac_episode_arr),
		# 	success_rates_minimum,
		# 	success_rates_0_1_quantile,
		# 	success_rates_median ,
		# 	success_rates_0_9_quantile ,
		# 	success_rates_maximum,
		# 	success_rates_mean,
		# 	np.mean(num_collisions_arr),
		# 	rewards_mean,
		# 	rewards_mean / self.num_agents,
		# 	rewards_mean / (self.num_agents * self.episode_length),
		# 	dists_trav_list,
		# 	time_taken_list,
		# 	time_fair_mean,  # Add mean value for time_fairness
		# 	time_fair_minimum,  # Add minimum value for time_fairness
		# 	time_fair_0_1_quantile,  # Add first quartile value for time_fairness
		# 	time_fair_median,  # Add median value for time_fairness
		# 	time_fair_0_9_quantile,  # Add third quartile value for time_fairness
		# 	time_fair_maximum,  # Add maximum value for time_fairness
		# 	time_stddev_mean,  # Add mean value for time_stddev_param
		# 	time_stddev_minimum,  # Add minimum value for time_stddev_param
		# 	time_stddev_0_1_quantile,  # Add first quartile value for time_stddev_param
		# 	time_stddev_median,  # Add median value for time_stddev_param
		# 	time_stddev_0_9_quantile,  # Add third quartile value for time_stddev_param
		# 	time_stddev_maximum,  # Add maximum value for time_stddev_param
		# 	dist_mean_mean,  # Add mean value for dist_mean_arr
		# 	dist_mean_minimum,  # Add minimum value for dist_mean_arr
		# 	dist_mean_0_1_quantile,  # Add first quartile value for dist_mean_arr
		# 	dist_mean_median,  # Add median value for dist_mean_arr
		# 	dist_mean_0_9_quantile,  # Add third quartile value for dist_mean_arr
		# 	dist_mean_maximum,  # Add maximum value for dist_mean_arr
		# 	time_mean_mean,  # Add mean value for time_mean_arr
		# 	time_mean_minimum,  # Add minimum value for time_mean_arr
		# 	time_mean_0_1_quantile,  # Add first quartile value for time_mean_arr
		# 	time_mean_median,  # Add median value for time_mean_arr
		# 	time_mean_0_9_quantile,  # Add third quartile value for time_mean_arr
		# 	time_mean_maximum,  # Add maximum value for time_mean_arr
		# 	total_dists_traveled_median,  # Add median value for total_dists_traveled
		# 	total_dists_traveled_mean,
		# 	total_dists_traveled_0_1_quantile,
		# 	total_dists_traveled_0_9_quantile,
		# 	total_dists_traveled_min,
		# 	total_dists_traveled_max,
		# 	total_time_taken_median,  # Add median value for total_time_taken
		# 	total_time_taken_mean,
		# 	total_time_taken_0_1_quantile,
		# 	total_time_taken_0_9_quantile,
		# 	total_time_taken_min,
		# 	total_time_taken_max			
		# ]

		# csv_data = [
		# 	self.num_obstacles, 
		# 	self.num_agents,
		# 	self.all_args.world_size,
		# 	self.episode_length,
		# 	self.all_args.render_episodes,
		# 	np.mean(frac_episode_arr),
		# 	success_rates_minimum,
		# 	success_rates_0_1_quantile,
		# 	success_rates_median ,
		# 	success_rates_0_9_quantile ,
		# 	success_rates_maximum,
		# 	success_rates_mean,
		# 	np.mean(num_collisions_arr),
		# 	rewards_mean,
		# 	rewards_mean / self.num_agents,
		# 	rewards_mean / (self.num_agents * self.episode_length),
		# 	dists_trav_list,
		# 	time_taken_list,
		# 	conformance_percentage_mean,
		# 	conformance_percentage_median,
		# 	conformance_percentage_std,
		# 	delta_space_mean,
		# 	delta_space_median,
		# 	delta_space_std,
		# 	time_fair_mean,  # Add mean value for time_fairness
		# 	time_fair_minimum,  # Add minimum value for time_fairness
		# 	time_fair_0_1_quantile,  # Add first quartile value for time_fairness
		# 	time_fair_median,  # Add median value for time_fairness
		# 	time_fair_0_9_quantile,  # Add third quartile value for time_fairness
		# 	time_fair_maximum,  # Add maximum value for time_fairness
		# 	time_stddev_mean,  # Add mean value for time_stddev_param
		# 	time_stddev_minimum,  # Add minimum value for time_stddev_param
		# 	time_stddev_0_1_quantile,  # Add first quartile value for time_stddev_param
		# 	time_stddev_median,  # Add median value for time_stddev_param
		# 	time_stddev_0_9_quantile,  # Add third quartile value for time_stddev_param
		# 	time_stddev_maximum,  # Add maximum value for time_stddev_param
		# 	dist_mean_mean,  # Add mean value for dist_mean_arr
		# 	dist_mean_minimum,  # Add minimum value for dist_mean_arr
		# 	dist_mean_0_1_quantile,  # Add first quartile value for dist_mean_arr
		# 	dist_mean_median,  # Add median value for dist_mean_arr
		# 	dist_mean_0_9_quantile,  # Add third quartile value for dist_mean_arr
		# 	dist_mean_maximum,  # Add maximum value for dist_mean_arr
		# 	time_mean_mean,  # Add mean value for time_mean_arr
		# 	time_mean_minimum,  # Add minimum value for time_mean_arr
		# 	time_mean_0_1_quantile,  # Add first quartile value for time_mean_arr
		# 	time_mean_median,  # Add median value for time_mean_arr
		# 	time_mean_0_9_quantile,  # Add third quartile value for time_mean_arr
		# 	time_mean_maximum,  # Add maximum value for time_mean_arr
		# 	total_dists_traveled_median,  # Add median value for total_dists_traveled
		# 	total_dists_traveled_mean,
		# 	total_dists_traveled_0_1_quantile,
		# 	total_dists_traveled_0_9_quantile,
		# 	total_dists_traveled_min,
		# 	total_dists_traveled_max,
		# 	total_time_taken_median,  # Add median value for total_time_taken
		# 	total_time_taken_mean,
		# 	total_time_taken_0_1_quantile,
		# 	total_time_taken_0_9_quantile,
		# 	total_time_taken_min,
		# 	total_time_taken_max,
		# 	fair_mean,  # Add mean value for fairness_param
		# 	fair_minimum,  # Add minimum value for fairness_param
		# 	fair_0_1_quantile,  # Add first quartile value for fairness_param
		# 	fair_median,  # Add median value for fairness_param
		# 	fair_0_9_quantile,  # Add third quartile value for fairness_param
		# 	fair_maximum,  # Add maximum value for fairness_param
		# 	spacing_violations_mean,
		# 	spacing_violations_median,
		# 	spacing_violations_std
		# ]


		csv_data = [self.num_agents,
					self.all_args.world_size,
					self.episode_length,
					self.all_args.render_episodes,
					conformance_percentage_mean,
					conformance_percentage_std,
					conformance_percentage_median,
					conformance_percentage_minimum,
					conformance_percentage_maximum,
					success_rates_mean,
					success_rates_0_9_quantile,
					success_rates_median,
					success_rates_minimum,
					success_rates_maximum,
					total_time_taken_mean,
					total_dists_traveled_0_9_quantile,
					total_time_taken_median,
					total_time_taken_min,
					total_time_taken_max,
					delta_space_mean,
					delta_space_std,
					delta_space_median,
					delta_space_minimum,
					delta_space_maximum,
					spacing_violations_mean,
					spacing_violations_std,
					spacing_violations_median, spacing_violations_minimum, spacing_violations_maximum, throughput_mean, throughput_std, throughput_median,
					throughput_min,
					throughput_max]
		# open the file in the write mode
		with open(str(self.all_args.model_dir)+'/'+str(self.all_args.model_name)+'_'+str(self.all_args.formation_type)+'_results_collect_final_merge_feb'+str(self.all_args.num_agents)+'.csv', 'a', newline="") as f:
			# create the csv writer
			writer = csv.writer(f)

			# write a row to the csv file
			writer.writerow(csv_data)

		
		# Save evaluation metrics summary (only active if --eval_mode flag is set)
		metrics_logger.save_summary()

		# if not get_metrics:
		# 	if self.all_args.save_gifs:
		# 		imageio.mimsave(str(self.gif_dir) + '/'+str(self.all_args.model_name)+'_testingrandom_'+str(self.all_args.num_agents)+'.gif',
		# 						all_frames, duration=self.all_args.ifi, loop=0)
