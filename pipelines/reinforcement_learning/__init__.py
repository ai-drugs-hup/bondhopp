"""RL fine-tuning for EGFR potency (RLCM).

  rl_denovo_train.py      the trainer of the released runs: de novo RLCM in one locked pocket (5CAV), with no
                          bandit. The pocket and the reference ligands come from the config.
  reward.py               RewardFunction — the potency reward (in-domain pIC50 + domain-pull
                          + QED/SA/connectivity - vdW clash). Docking is NOT in the loop.
  applicability_domain.py ApplicabilityDomain — kNN ECFP4 Tanimoto-to-train -> confidence weight w(s).
  size_pool.py            SizePool — de novo rollouts: the ligand size N is drawn from the in-domain actives.
  arm_pool.py             ArmPool — the reference ligands ("arms") featurized against the locked pocket. The
                          largest one is the donor of the pocket for SizePool.
  build_arm_set_for_pocket.py  re-places the reference ligands into the frame of the pocket in use.
  eval_rl_policies.py     samples saved policies side by side and scores them.
"""
from pipelines.reinforcement_learning.applicability_domain import ApplicabilityDomain  # noqa: F401
from pipelines.reinforcement_learning.reward import RewardFunction  # noqa: F401
from pipelines.reinforcement_learning.arm_pool import ArmPool  # noqa: F401
