import os
import sys
import itertools
import re
import torch
import yaml
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, Optional, Tuple

# ── Silence OpenBabel kekulization / bond-order warnings ──────────────────────
from diffusion_hopping.compat.lazy_openbabel import openbabel as _ob  # lazy: see that module
_ob.obErrorLog.SetOutputLevel(0)
_ob.obErrorLog.StopLogging()
_ob_handler = _ob.OBMessageHandler()

# ── Suppress RDKit C++ stderr (valence / sanitization errors) ────────────────
from rdkit import RDLogger as _RDLogger
_RDLogger.DisableLog("rdApp.*")

from diffusion_hopping.model.enum import Architecture
from utils._util_consistency import get_consistency_models, get_datamodule
from consistency.models_consistency import ConsistencySamplingAndEditing_DiffHopp, karras_schedule
from diffusion_hopping.data.featurization import ProteinLigandSimpleFeaturization
from diffusion_hopping.data.protein_ligand import Protein, Ligand, ProteinLigandComplex
from diffusion_hopping.analysis.metrics import (
	MolecularConnectivity,
	MolecularLargestFragmentFraction,
	MolecularLipinski,
	MolecularLogP,
	MolecularMeanNNDistance,
	MolecularNovelty,
	MolecularNumFragments,
	MolecularQEDValue,
	MolecularSAScore,
)
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, RDConfig, rdMolDescriptors
import sys

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
from rdkit.Contrib.SA_Score import sascorer  # type: ignore
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader
from diffusion_hopping.model import util as util
from reward_model.model import GVPRewardRegressor

TURBOHOPP_ATOM_TYPES = ["C", "N", "O", "S", "B", "Br", "Cl", "P", "I", "F"]
ATOM_SYMBOL_TO_INDEX = {symbol: idx for idx, symbol in enumerate(TURBOHOPP_ATOM_TYPES)}

def _strip_known_prefixes(key: str) -> str:
	prefixes = (
		"module.",
		"model.",
		"student_model.",
		"module.student_model.",
		"model.student_model.",
	)
	for prefix in prefixes:
		if key.startswith(prefix):
			return key[len(prefix) :]
	return key

def _extract_state_dict(ckpt_obj: Dict) -> Dict[str, torch.Tensor]:
	if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
		return ckpt_obj["state_dict"]
	if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
		return ckpt_obj["model"]
	if isinstance(ckpt_obj, dict):
		return ckpt_obj
	raise ValueError("Unsupported checkpoint format: expected a dict-like checkpoint")

def _get_tensor_from_state_dict_by_suffix(state_dict: Dict[str, torch.Tensor], suffix: str) -> Optional[torch.Tensor]:
	if suffix in state_dict and isinstance(state_dict[suffix], torch.Tensor):
		return state_dict[suffix]
	for key, value in state_dict.items():
		if key.endswith(suffix) and isinstance(value, torch.Tensor):
			return value
	return None

def _infer_consistency_params_from_state_dict(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
	inferred: Dict[str, int] = {}

	# Infer if attention was used based on whether attention-related keys exist in the checkpoint
	has_attention = any("attention" in key or "attn" in key for key in raw_state_dict.keys())
	inferred["attention"] = has_attention

	atom_encoder_bias = _get_tensor_from_state_dict_by_suffix(
		raw_state_dict,
		"consistency_model.estimator.atom_encoder.2.bias",
	)
	if isinstance(atom_encoder_bias, torch.Tensor) and atom_encoder_bias.ndim == 1:
		inferred["joint_features"] = int(atom_encoder_bias.shape[0])

	sigma_embed_w = _get_tensor_from_state_dict_by_suffix(
		raw_state_dict,
		"consistency_model.estimator.sigma_embed.0.weight",
	)
	if isinstance(sigma_embed_w, torch.Tensor) and sigma_embed_w.ndim == 2 and sigma_embed_w.shape[1] == 1:
		inferred["hidden_features"] = int(sigma_embed_w.shape[0] // 2)

	layer_ids = []
	for key in raw_state_dict.keys():
		if ".gvp.layers." in key:
			try:
				part = key.split(".gvp.layers.", 1)[1]
				layer_ids.append(int(part.split(".", 1)[0]))
			except Exception:
				pass
	if layer_ids:
		inferred["num_layers"] = max(layer_ids) + 1

	return inferred

def _build_loadable_state_dict(
		raw_state_dict: Dict[str, torch.Tensor],
		target_state_dict: Dict[str, torch.Tensor],
	) -> Tuple[Dict[str, torch.Tensor], int]:
	target_set = set(target_state_dict.keys())
	remapped = {}
	overlap = 0

	for key, value in raw_state_dict.items():
		cleaned = _strip_known_prefixes(key)
		if cleaned in target_set:
			target_value = target_state_dict[cleaned]
			if isinstance(value, torch.Tensor) and isinstance(target_value, torch.Tensor) and value.shape != target_value.shape:
				# A skipped protein-encoder tensor is ~4 of hundreds, so coverage checks still
				# pass while the pocket encoder stays randomly initialised. That is a wrong
				# result that looks right; refuse instead.
				if "residue_encoder" in cleaned or "protein" in cleaned:
					raise ValueError(
						f"refusing to load {cleaned}: checkpoint {tuple(value.shape)} vs model "
						f"{tuple(target_value.shape)} -- pocket-featurisation mismatch "
						"(protein_features 20 = C-alpha, 10 = all-atom).")
				continue
			overlap += 1
			remapped[cleaned] = value

	# Fall back to raw dictionary when prefixes are already aligned.
	if overlap == 0:
		for key, value in raw_state_dict.items():
			if key in target_set:
				target_value = target_state_dict[key]
				if isinstance(value, torch.Tensor) and isinstance(target_value, torch.Tensor) and value.shape != target_value.shape:
					continue
				remapped[key] = value
		overlap = len(remapped)

	return remapped, overlap

def _load_yaml_overrides(config_path: str) -> Dict:
	with open(config_path, "r", encoding="utf-8") as f:
		cfg = yaml.safe_load(f)
	return cfg if isinstance(cfg, dict) else {}

def _load_experiment_config(exp_dir: str) -> Dict:
	"""
	Try to load config from experiment directory.
	Looks for model_config.yaml, lit_cm_config.yaml, etc. in {exp_dir}/configs/
	Returns merged config or empty dict if not found.
	"""
	exp_path = Path(exp_dir)
	config_dir = exp_path / "configs"
	
	if not config_dir.is_dir():
		print(f"[WARNING] Config directory not found: {config_dir}")
		return {}
	
	merged_config = {}
	config_files = ["model_config.yaml", "lit_cm_config.yaml", "train_config_snapshot.yaml"]
	
	for config_file in config_files:
		config_path = config_dir / config_file
		if config_path.is_file():
			try:
				cfg = _load_yaml_overrides(str(config_path))
				if cfg:
					merged_config.update(cfg)
					print(f"[INFO] Loaded config from: {config_path}")
			except Exception as e:
				print(f"[WARNING] Failed to load {config_path}: {e}")
		else:
			print(f"[DEBUG] Config file not found: {config_path}")
	
	if not merged_config:
		print(f"[WARNING] No config files found in {config_dir}")
	
	return merged_config

def _extract_reward_state_dict(ckpt_obj: Dict) -> Dict[str, torch.Tensor]:
	if isinstance(ckpt_obj, dict) and "model_state_dict" in ckpt_obj:
		return ckpt_obj["model_state_dict"]
	if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
		state_dict = ckpt_obj["state_dict"]
		remapped = {}
		for key, value in state_dict.items():
			if key.startswith("model."):
				remapped[key[len("model.") :]] = value
			else:
				remapped[key] = value
		return remapped
	if isinstance(ckpt_obj, dict):
		return ckpt_obj
	raise ValueError("Unsupported reward checkpoint format")

def _infer_reward_kwargs(state_dict: Dict[str, torch.Tensor], ckpt_obj: Dict) -> Dict:
	if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("model_kwargs"), dict):
		return dict(ckpt_obj["model_kwargs"])

	atom_embedding = state_dict.get("atom_embedding.weight")
	regressor_weight = state_dict.get("regressor.0.weight")
	embedding_in_wh = state_dict.get("gvp.embedding_in.1.W_h")

	# Pose-only (no-ECFP) checkpoints have no ecfp_mlp.* keys -> pool_dim = hidden_scalar*3 (no +512).
	use_ecfp = any(k.startswith("ecfp_mlp.") for k in state_dict.keys())
	ecfp_dim = 512 if use_ecfp else 0

	num_atom_types = int(atom_embedding.shape[0]) if isinstance(atom_embedding, torch.Tensor) else 100
	atom_embed_dim = int(atom_embedding.shape[1]) if isinstance(atom_embedding, torch.Tensor) else 64

	# pool_dim = hidden_scalar*3 + ecfp_dim  ->  hidden_scalar = (pool_dim - ecfp_dim) // 3
	hidden_scalar = int((regressor_weight.shape[1] - ecfp_dim) // 3) if isinstance(regressor_weight, torch.Tensor) else 128
	hidden_vector = int(embedding_in_wh.shape[0]) if isinstance(embedding_in_wh, torch.Tensor) else 16
	
	layer_ids = []
	for key in state_dict.keys():
		match = re.search(r"^gvp\.layers\.(\d+)\.", key)
		if match:
			layer_ids.append(int(match.group(1)))
	num_layers = (max(layer_ids) + 1) if layer_ids else 4
	
	# Infer if attention was used in the GVP Network
	has_attention = any("attention" in key or "attn" in key for key in state_dict.keys())

	return {
		"num_atom_types": num_atom_types,
		"atom_embed_dim": atom_embed_dim,
		"hidden_scalar": hidden_scalar,
		"hidden_vector": hidden_vector,
		"num_layers": num_layers,
		"attention": has_attention,
		"dropout": 0.1,
		"use_ecfp": use_ecfp,
	}

class RewardModelScorer:
	def __init__(self, checkpoint_path: str, device=None) -> None:
		self.checkpoint_path = checkpoint_path
		ckpt_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
		state_dict = _extract_reward_state_dict(ckpt_obj)
		model_kwargs = _infer_reward_kwargs(state_dict, ckpt_obj)
		self.model = GVPRewardRegressor(**model_kwargs)
		self.model.load_state_dict(state_dict, strict=False)
		self.model.eval()
		# P2 (perf): historically the scorer ran on CPU one mol at a time (inspect_molecule). Pin it to a device
		# (default = cuda if present) so predict_pic50_batch can score the whole RL batch in ONE forward. eval()
		# already disabled dropout -> batched == per-mol up to float ordering (global_*_pool is data.batch-keyed,
		# edge_index is per-graph offset by PyG Batch, so no cross-molecule leakage).
		self.device = torch.device(device) if device is not None \
			else torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.model.to(self.device)
		self.model_kwargs = model_kwargs
		self.max_atom_types = int(model_kwargs.get("num_atom_types", len(TURBOHOPP_ATOM_TYPES)))

	@torch.no_grad()
	def predict_pic50_batch(self, mols):
		"""Batched pIC50 for a list of mols -> list aligned with `mols` (None where the mol can't be graphed).
		One GPU forward over all valid mols instead of len(mols) serial CPU forwards. Numerically equal to
		mapping inspect_molecule()/score() per-mol (eval-mode, batch-keyed pooling) -> a pure speed change."""
		graphs, idx = [], []
		for i, mol in enumerate(mols):
			g = self._mol_to_graph(mol, self.max_atom_types)
			if g is not None:
				graphs.append(g)
				idx.append(i)
		out = [None] * len(mols)
		if not graphs:
			return out
		batch = Batch.from_data_list(graphs).to(self.device)
		preds = self.model(batch).view(-1).detach().cpu().tolist()
		for j, i in enumerate(idx):
			out[i] = float(preds[j])
		return out

	@staticmethod
	def _mol_to_graph_with_reason(mol: Optional[Chem.Mol], max_atom_types: int) -> Tuple[Optional[Data], str]:
		if mol is None:
			return None, "mol_is_none"
		mol = Chem.RemoveHs(mol)
		if mol is None:
			return None, "mol_is_none_after_remove_hs"
		if mol.GetNumAtoms() < 2 or mol.GetNumConformers() == 0:
			return None, f"insufficient_atoms_or_confs:atoms={mol.GetNumAtoms()},confs={mol.GetNumConformers()}"

		# ECFP4 Fingerprint (new MorganGenerator API – no deprecation warnings)
		from rdkit.Chem import rdFingerprintGenerator
		try:
			Chem.GetSymmSSSR(mol) # Initialize RingInfo to prevent segfaults
			_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
			fpt = _gen.GetFingerprintAsNumPy(mol)
			ecfp = [float(b) for b in fpt]
		except Exception:
			ecfp = [0.0] * 2048

		conf = mol.GetConformer()
		z = []
		pos = []
		edge_index = [[], []]
		for atom in mol.GetAtoms():
			atom_type_idx = ATOM_SYMBOL_TO_INDEX.get(atom.GetSymbol(), -1)
			if atom_type_idx == -1 or atom_type_idx >= max_atom_types:
				return None, f"unsupported_atom_type:{atom.GetSymbol()}"
			z.append(atom_type_idx)
			point = conf.GetAtomPosition(atom.GetIdx())
			pos.append([float(point.x), float(point.y), float(point.z)])
		for bond in mol.GetBonds():
			src = bond.GetBeginAtomIdx()
			dst = bond.GetEndAtomIdx()
			edge_index[0].extend([src, dst])
			edge_index[1].extend([dst, src])
		if len(edge_index[0]) == 0:
			return None, "no_bonds"
		return Data(
			z=torch.tensor(z, dtype=torch.long),
			pos=torch.tensor(pos, dtype=torch.float32),
			edge_index=torch.tensor(edge_index, dtype=torch.long),
			ecfp=torch.tensor([ecfp], dtype=torch.float32),
		), "ok"

	@staticmethod
	def _mol_to_graph(mol: Optional[Chem.Mol], max_atom_types: int = len(TURBOHOPP_ATOM_TYPES)) -> Optional[Data]:
		graph, _ = RewardModelScorer._mol_to_graph_with_reason(mol, max_atom_types)
		return graph

	@staticmethod
	def _rdkit_validity(mol: Optional[Chem.Mol]) -> Tuple[bool, str]:
		if mol is None:
			return False, "mol_is_none"
		try:
			sanitized = Chem.Mol(mol)
			Chem.SanitizeMol(sanitized)
			return True, "ok"
		except Exception as exc:
			return False, f"sanitization_failed:{str(exc)[:50]}"

	@staticmethod
	def _to_smiles(mol: Optional[Chem.Mol]) -> Tuple[Optional[str], str]:
		if mol is None:
			return None, "mol_is_none"
		try:
			smiles = Chem.MolToSmiles(mol, canonical=True)
			if not smiles:
				return None, "empty_smiles"
			return smiles, "ok"
		except Exception as exc:
			return None, f"smiles_failed:{str(exc)[:50]}"

	@torch.no_grad()
	def inspect_molecule(self, mol: Optional[Chem.Mol]) -> Dict[str, object]:
		rdkit_valid, rdkit_reason = self._rdkit_validity(mol)
		smiles, smiles_reason = self._to_smiles(mol)
		graph, reward_parse_reason = self._mol_to_graph_with_reason(mol, self.max_atom_types)

		result: Dict[str, object] = {
			"rdkit_valid": bool(rdkit_valid),
			"rdkit_reason": rdkit_reason,
			"smiles": smiles,
			"smiles_reason": smiles_reason,
			"reward_parseable": graph is not None,
			"reward_parse_reason": reward_parse_reason,
			"predicted_pIC50": None,
		}
		if graph is None:
			return result

		try:
			device = next(self.model.parameters()).device
			graph = graph.to(device)
			graph.batch = torch.zeros(graph.z.size(0), dtype=torch.long, device=device)
			result["predicted_pIC50"] = float(self.model(graph).item())
		except Exception as exc:
			result["reward_parseable"] = False
			result["reward_parse_reason"] = f"reward_forward_failed:{exc}"
			result["predicted_pIC50"] = None
		return result

	@torch.no_grad()
	def score(self, mol: Optional[Chem.Mol]) -> Optional[float]:
		graph = self._mol_to_graph(mol, self.max_atom_types)
		if graph is None:
			return None
		device = next(self.model.parameters()).device
		graph = graph.to(device)
		graph.batch = torch.zeros(graph.z.size(0), dtype=torch.long, device=device)
		return float(self.model(graph).item())

def _resolve_c_alpha_only(dataset_name: str) -> bool:
	"""Match get_datamodule's protein featurization choice EXACTLY.

	The token 'full' is overloaded: pdbbind_FULL (the large dataset, incl. _clean_recovered) uses
	c_alpha residue one-hot (20-dim, c_alpha_only=True), whereas the all-atom-protein '_full' SUFFIX
	variants use atom-level features (c_alpha_only=False). So '"full" in name' is wrong — it set
	c_alpha_only=False for pdbbind_full_clean_recovered and produced 10-dim protein features that the
	20-dim residue_encoder rejects. Mirror get_datamodule instead.
	"""
	if dataset_name.endswith(("_allatom", "_allatom8")):
		return False                     # element one-hot (10-dim); get_datamodule's all-atom branch
	if dataset_name in ("pdbbind_egfr_finetune", "pdbbind_full", "pdbbind_full_clean_recovered"):
		return True
	parts = dataset_name.split("_")
	if len(parts) == 1:
		return True
	if len(parts) == 2:
		return parts[1] != "full"        # *_filtered -> True, *_full (all-atom) -> False
	if len(parts) == 3:
		return not (parts[1] == "filtered" and parts[2] == "full")
	return True


def _trims_to_ligand(dataset_name: str) -> bool:
	"""The *_allatom8 sets keep only protein atoms within 8 A of a ligand atom (build_allatom_dataset)."""
	return dataset_name.endswith("_allatom8")


def _trim_protein_to_ligand(item, max_dist: float = 8.0):
	"""Drop protein atoms farther than max_dist from every ligand atom, exactly as the dataset build did.

	The featuriser crops whole residues (350 nodes on 5CAV); the all-atom8 model trained on 219 of them.
	Only x and pos are per-atom fields on the protein.
	"""
	keep = torch.cdist(item["protein"].pos.float(), item["ligand"].pos.float()).min(dim=1).values <= max_dist
	if not bool(keep.any()):
		raise ValueError(f"no protein atom within {max_dist} A of the ligand")
	item["protein"].pos = item["protein"].pos[keep]
	item["protein"].x = item["protein"].x[keep]
	return item


def _build_custom_generation_batch(
	protein_pdb_path: str,
	ligand_sdf_dir: str,
	dataset_name: str,
	generation_batch_size: int,
	device: torch.device,
) -> Tuple[Data, Dict]:
	"""Build a batch from custom protein PDB and ligand SDF files."""
	ligand_dir = os.path.abspath(ligand_sdf_dir)
	sdf_paths = sorted([
		os.path.join(ligand_dir, name)
		for name in os.listdir(ligand_dir)
		if name.lower().endswith(".sdf")
	])
	if not sdf_paths:
		raise ValueError(f"No SDF files found in custom ligand directory: {ligand_dir}")

	use_c_alpha_only = _resolve_c_alpha_only(dataset_name)
	featurizer = ProteinLigandSimpleFeaturization(c_alpha_only=use_c_alpha_only, cutoff=8.0, mode="residue")

	protein = Protein(protein_pdb_path)
	featurized = []
	used_ligand_paths = []
	skipped_ligands = []
	for sdf_path in sdf_paths:
		if len(featurized) >= generation_batch_size:
			break
		try:
			ligand = Ligand(sdf_path)
			complex_obj = ProteinLigandComplex(
				protein=protein,
				ligand=ligand,
				identifier=os.path.splitext(os.path.basename(sdf_path))[0],
			)
			featurized_item = featurizer(complex_obj)
			if _trims_to_ligand(dataset_name):
				featurized_item = _trim_protein_to_ligand(featurized_item)
			featurized.append(featurized_item)
			used_ligand_paths.append(sdf_path)
		except Exception as exc:
			skipped_ligands.append((sdf_path, str(exc)))

	if not featurized:
		raise ValueError(
			"No valid custom ligand-protein pairs could be featurized. "
			"Check your protein PDB and ligand SDF files."
		)

	loader = PyGDataLoader(featurized, batch_size=len(featurized), shuffle=False, num_workers=0)
	batch = next(iter(loader)).to(device)
	stats = {
		"input_ligands_found": len(sdf_paths),
		"input_ligands_used": len(used_ligand_paths),
		"input_ligands_skipped": len(skipped_ligands),
		"used_ligand_paths": used_ligand_paths,
		"skipped_ligands": skipped_ligands,
	}
	return batch, stats

def _iter_custom_ligand_paths(ligand_sdf_dir: str):
	ligand_dir = os.path.abspath(ligand_sdf_dir)
	for name in sorted(os.listdir(ligand_dir)):
		if name.lower().endswith(".sdf"):
			yield os.path.join(ligand_dir, name)

def _build_single_custom_generation_batch(
	protein_pdb_path: str,
	ligand_sdf_path: str,
	dataset_name: str,
	device: torch.device,
) -> Tuple[Data, Dict]:
	use_c_alpha_only = _resolve_c_alpha_only(dataset_name)
	featurizer = ProteinLigandSimpleFeaturization(c_alpha_only=use_c_alpha_only, cutoff=8.0, mode="residue")

	protein = Protein(protein_pdb_path)
	ligand = Ligand(ligand_sdf_path)
	complex_obj = ProteinLigandComplex(
		protein=protein,
		ligand=ligand,
		identifier=os.path.splitext(os.path.basename(ligand_sdf_path))[0],
	)
	item = featurizer(complex_obj)
	if _trims_to_ligand(dataset_name):
		item = _trim_protein_to_ligand(item)
	loader = PyGDataLoader([item], batch_size=1, shuffle=False, num_workers=0)
	batch = next(iter(loader)).to(device)
	return batch, {
		"ligand_path": ligand_sdf_path,
		"ligand_identifier": complex_obj.identifier,
	}

def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Load TurboHopp consistency checkpoint and evaluate with a reward model."
	)
	parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
	parser.add_argument(
		"--checkpoint-only",
		action="store_true",
		help="Only inspect checkpoint tensor names/shapes without building model or loading data",
	)
	parser.add_argument(
		"--max-params",
		type=int,
		default=0,
		help="Max number of parameter shapes to print (0 prints all)",
	)
	parser.add_argument("--config", type=str, default="", help="Optional YAML config path (overrides auto-loaded experiment config)")
	parser.add_argument("--consistency-exp-dir", type=str, default="", help="Path to consistency model experiment directory (auto-loads config from configs/)")
	parser.add_argument("--data-dir", type=str, default="", help="Dataset root directory")
	parser.add_argument("--dataset-name", type=str, default="pdbbind_filtered")
	parser.add_argument("--batch-size", type=int, default=1)
	parser.add_argument("--num-workers", type=int, default=1)
	parser.add_argument("--T", type=int, default=100)
	parser.add_argument("--hidden-features", type=int, default=256)
	parser.add_argument("--joint-features", type=int, default=128)
	parser.add_argument("--num-layers", type=int, default=6)
	parser.add_argument("--ligand-features", type=int, default=10)
	parser.add_argument("--protein-features", type=int, default=20)
	parser.add_argument("--condition-on-fg", action="store_true")
	parser.add_argument("--attention", action="store_true")
	parser.add_argument(
		"--edge-cutoff",
		type=float,
		nargs=2,
		default=[5.0, 5.0],
		help="Two values for ligand/protein cutoffs; first cutoff is None in model ctor",
	)
	parser.add_argument("--sigma", type=float, default=0.5, help="Noise scale used in estimator forward")
	parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
	parser.add_argument("--score-reward", action="store_true", default=True, help="Generate one molecule and score it with the reward model")
	parser.add_argument("--no-score-reward", action="store_false", dest="score_reward", help="Disable reward scoring")
	parser.add_argument(
		"--reward-checkpoint-path",
		type=str,
		required=True,
		help="Path to the reward model checkpoint used for scoring",
	)
	parser.add_argument(
		"--custom-protein-pdb",
		type=str,
		default="",
		help="Optional path to custom protein PDB file for generation",
	)
	parser.add_argument(
		"--custom-ligand-sdf-dir",
		type=str,
		default="",
		help="Optional path to directory containing custom ligand SDF files",
	)
	parser.add_argument(
		"--test-generation",
		action="store_true",
		default=False,
		help="Test model by generating molecules from data",
	)
	parser.add_argument(
		"--num-test-molecules",
		type=int,
		default=1,
		help="Number of molecules to generate per pocket (per input ligand SDF)",
	)
	parser.add_argument(
		"--num-pockets",
		type=int,
		default=0,
		help="Number of input pockets (ligand SDFs) to generate from. 0 = use all SDFs in the directory.",
	)
	parser.add_argument(
		"--output-dir",
		type=str,
		default="results/inspect_consistency_model",
		help="Directory to store results and generated molecules",
	)
	return parser.parse_args()

def _print_checkpoint_shapes(state_dict: Dict[str, torch.Tensor], max_params: int = 0) -> None:
	items = list(state_dict.items())
	if max_params > 0:
		items = items[:max_params]

	print("\n=== Checkpoint Parameter Shapes ===")
	for name, tensor in items:
		if isinstance(tensor, torch.Tensor):
			print(f"{name}: {tuple(tensor.shape)}")
		else:
			print(f"{name}: <non-tensor: {type(tensor).__name__}>")

	if max_params > 0 and len(state_dict) > max_params:
		print(f"... truncated {len(state_dict) - max_params} additional parameters")

def _score_generated_batch(scorer: RewardModelScorer, molecules):
	scores = []
	invalid_count = 0
	for mol in molecules:
		score = scorer.score(mol)
		if score is None:
			invalid_count += 1
			continue
		scores.append(score)
	return scores, invalid_count

def _build_metric_objects(train_smiles):
	return {
		"Novelty": MolecularNovelty(train_smiles),
		"Connectivity": MolecularConnectivity(),
		"LargestFragment": MolecularLargestFragmentFraction(),
		"NumFragments": MolecularNumFragments(),
		"MeanNNDistance": MolecularMeanNNDistance(),
		"Lipinski": MolecularLipinski(),
		"LogP": MolecularLogP(),
		"QED": MolecularQEDValue(),
		"SAScore": MolecularSAScore(),
	}

def _compute_generated_molecule_metrics(molecules, train_smiles, protein_pos=None):
	metrics = _build_metric_objects(train_smiles)
	metric_values = {}
	train_smiles_set = set(train_smiles)

	valid_molecules = [mol for mol in molecules if mol is not None]
	for metric_name, metric in metrics.items():
		if valid_molecules:
			metric.update(valid_molecules)
			value = metric.compute()
			if isinstance(value, torch.Tensor):
				value = float(value.detach().cpu().item())
			metric_values[metric_name] = value
		else:
			metric_values[metric_name] = None

	import numpy as np
	from scipy.spatial import distance

	per_molecule = []
	for idx, mol in enumerate(molecules):
		mol_id = idx + 1
		if mol is None:
			per_molecule.append({
				"id": mol_id,
				"smiles": None,
				"valid": False,
				"connectivity": None,
				"connected_fraction": None,
				"num_fragments": None,
				"mean_nn_distance": None,
				"lipinski": None,
				"logp": None,
				"qed": None,
				"sascore": None,
				"novel": None,
				"min_dist_to_protein": None,
				"centroid_dist_to_protein": None,
			})
			continue

		smiles = Chem.MolToSmiles(mol, canonical=True)
		if not smiles:
			smiles = None

		# Continuous connectivity companions (see metrics.py): largest-fragment ratio,
		# fragment count, and nearest-neighbour bond distance from the 3D conformer.
		frags = Chem.GetMolFrags(mol, asMols=True)
		num_fragments = len(frags)
		n_atoms = mol.GetNumAtoms()
		connected_fraction = (
			max(f.GetNumAtoms() for f in frags) / n_atoms if n_atoms > 0 and frags else None
		)
		mean_nn_distance = None
		try:
			if mol.GetNumConformers() > 0 and n_atoms >= 2:
				conf = mol.GetConformer()
				coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)])
				dmat = distance.cdist(coords, coords)
				np.fill_diagonal(dmat, np.inf)
				mean_nn_distance = float(dmat.min(axis=1).mean())
		except Exception:
			pass

		lipinski_score = int(
			(Descriptors.ExactMolWt(mol) < 500)
			+ (Lipinski.NumHDonors(mol) <= 5)
			+ (Lipinski.NumHAcceptors(mol) <= 10)
			+ (-2 <= Crippen.MolLogP(mol) <= 5)
			+ (rdMolDescriptors.CalcNumRotatableBonds(mol) <= 10)
		)

		min_dist = None
		centroid_dist = None
		if protein_pos is not None:
			try:
				conf = mol.GetConformer()
				ligand_coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
				if len(ligand_coords) > 0 and len(protein_pos) > 0:
					min_dist = float(np.min(distance.cdist(ligand_coords, protein_pos)))
					centroid_dist = float(np.linalg.norm(np.mean(ligand_coords, axis=0) - np.mean(protein_pos, axis=0)))
			except Exception:
				pass

		per_molecule.append({
			"id": mol_id,
			"smiles": smiles,
			"valid": True,
			"connectivity": 1 if num_fragments == 1 else 0,
			"connected_fraction": connected_fraction,
			"num_fragments": num_fragments,
			"mean_nn_distance": mean_nn_distance,
			"lipinski": lipinski_score,
			"logp": float(Crippen.MolLogP(mol)),
			"qed": float(QED.qed(mol)),
			"sascore": float(sascorer.calculateScore(mol)),
			"novel": None if smiles is None else (1 if smiles not in train_smiles_set else 0),
			"min_dist_to_protein": min_dist,
			"centroid_dist_to_protein": centroid_dist,
		})

	if protein_pos is not None:
		valid_dists = [d["min_dist_to_protein"] for d in per_molecule if d["min_dist_to_protein"] is not None]
		centroid_dists = [d["centroid_dist_to_protein"] for d in per_molecule if d["centroid_dist_to_protein"] is not None]
		if valid_dists:
			metric_values["min_dist_to_protein_avg"] = float(np.mean(valid_dists))
			metric_values["min_dist_to_protein_min"] = float(np.min(valid_dists))
			metric_values["min_dist_to_protein_max"] = float(np.max(valid_dists))
		if centroid_dists:
			metric_values["centroid_dist_to_protein_avg"] = float(np.mean(centroid_dists))

	return metric_values, per_molecule


def _select_num_test_molecules(batch, num_test_molecules: int, device: torch.device):
	if num_test_molecules <= 0:
		raise ValueError("--num-test-molecules must be greater than 0")
	if batch.num_graphs == num_test_molecules:
		return batch

	data_list = batch.to_data_list()
	if len(data_list) >= num_test_molecules:
		data_list = data_list[:num_test_molecules]
	else:
		data_list = list(itertools.islice(itertools.cycle(data_list), num_test_molecules))
	loader = PyGDataLoader(data_list, batch_size=len(data_list), shuffle=False, num_workers=0)
	return next(iter(loader)).to(device)

def _write_valid_molecules_to_sdf(
	molecules,
	molecule_details,
	output_dir: str,
	group_name: Optional[str] = None,
) -> Dict[str, object]:
	generated_dir = Path(output_dir) / "generated_molecules"
	if group_name:
		generated_dir = generated_dir / group_name
	generated_dir.mkdir(parents=True, exist_ok=True)

	written_files = []
	for index, (mol, details) in enumerate(zip(molecules, molecule_details)):
		if mol is None or not details.get("valid", False):
			continue

		file_path = generated_dir / f"generated_{index}.sdf"
		writer = Chem.SDWriter(str(file_path))
		mol_to_write = Chem.Mol(mol)
		for key, value in details.items():
			if value is None:
				continue
			mol_to_write.SetProp(str(key), str(value))
		writer.write(mol_to_write)
		writer.close()
		written_files.append(str(file_path))

	return {
		"generated_dir": str(generated_dir),
		"written_count": len(written_files),
		"written_files": written_files,
	}

def main() -> None:
	args = parse_args()
	if not args.ckpt:
		raise ValueError("Missing checkpoint path. Pass --ckpt /path/to/checkpoint.ckpt")

	os.makedirs(args.output_dir, exist_ok=True)
	run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

	print(f"[INFO] Loading Consistency model checkpoint: {args.ckpt}")
	print(f"[INFO] Reward Checkpoint: {args.reward_checkpoint_path}")
	ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
	raw_state_dict = _extract_state_dict(ckpt)
	print(f"[INFO] Total Checkpoint entries: {len(raw_state_dict)}")

	if args.checkpoint_only:
		return

	# Load configuration: prioritize --config, then --consistency-exp-dir, then defaults
	yaml_cfg = {}
	
	if args.config:
		print(f"[INFO] Loading config from: {args.config}")
		try:
			yaml_cfg = _load_yaml_overrides(args.config)
		except Exception as e:
			print(f"[WARNING] Failed to load config from {args.config}: {e}")
			print("[WARNING] Using default parameters instead")
	elif args.consistency_exp_dir:
		print(f"[INFO] Attempting to load config from experiment directory: {args.consistency_exp_dir}")
		yaml_cfg = _load_experiment_config(args.consistency_exp_dir)
		if not yaml_cfg:
			print("[WARNING] No config loaded from experiment directory; using default parameters")
	else:
		print("[INFO] No config specified (--config or --consistency-exp-dir); using default parameters")

	# Apply config overrides to args
	if yaml_cfg:
		model_cfg = yaml_cfg.get("model_config", {})
		if args.dataset_name == "pdbbind_filtered":
			args.dataset_name = model_cfg.get("dataset_name", args.dataset_name)
		if not args.data_dir:
			args.data_dir = model_cfg.get("data_dir", args.data_dir)
		args.batch_size = int(yaml_cfg.get("batch_size", args.batch_size))
		args.T = int(yaml_cfg.get("final_timesteps", args.T))
		args.hidden_features = int(model_cfg.get("hidden_features", args.hidden_features))
		args.joint_features = int(model_cfg.get("joint_features", args.joint_features))
		args.num_layers = int(model_cfg.get("num_layers", args.num_layers))
		args.condition_on_fg = bool(model_cfg.get("condition_on_fg", args.condition_on_fg))
		args.attention = bool(model_cfg.get("attention", args.attention))
		args.protein_features = int(model_cfg.get("protein_features", args.protein_features))
		args.ligand_features = int(model_cfg.get("ligand_features", getattr(args, "ligand_features", 10)))
		print(f"[INFO] Applied config overrides: T={args.T}, num_layers={args.num_layers}, dataset={args.dataset_name}, protein_features={args.protein_features}")

	checkpoint_arch = _infer_consistency_params_from_state_dict(raw_state_dict)
	for key in ("hidden_features", "joint_features", "num_layers", "attention", "protein_features"):
		inferred_value = checkpoint_arch.get(key)
		if inferred_value is not None and getattr(args, key) != inferred_value:
			print(
				f"[INFO] Overriding {key} from {getattr(args, key)} to checkpoint-inferred value {inferred_value}"
			)
			setattr(args, key, inferred_value)
	if checkpoint_arch:
		print(f"[INFO] Checkpoint-inferred architecture: {checkpoint_arch}")

	if not args.data_dir:
		raise ValueError("Missing data directory. Pass --data-dir, --config, or --consistency-exp-dir with model_config.data_dir")

	device = torch.device(args.device)
	edge_cutoff = (None, args.edge_cutoff[0], args.edge_cutoff[1])

	student_model, _, _ = get_consistency_models(
		hidden_features=args.hidden_features,
		num_layers=args.num_layers,
		joint_features=args.joint_features,
		condition_on_fg=args.condition_on_fg,
		architecture=Architecture.GVP,
		lr=1e-4,
		T=args.T,
		edge_cutoff=edge_cutoff,
		ligand_features=args.ligand_features,
		protein_features=args.protein_features,
		attention=args.attention,
	)
	student_model.eval().to(device)

	remapped_state_dict, overlap = _build_loadable_state_dict(
		raw_state_dict,
		student_model.state_dict(),
	)
	if overlap == 0:
		raise RuntimeError(
			"No matching keys found between checkpoint and model. "
			"Check model hyperparameters and checkpoint type."
		)

	missing, unexpected = student_model.load_state_dict(remapped_state_dict, strict=False)
	print(f"[INFO] Matched keys: {overlap}")
	print(f"[INFO] Missing keys: {len(missing)}")
	print(f"[INFO] Unexpected keys after remap: {len(unexpected)}")

	# Load data from custom batch or standard datamodule
	if args.custom_protein_pdb and args.custom_ligand_sdf_dir:
		print("\n[INFO] Building custom data inputs...")
		reference_datamodule = get_datamodule(
			dataset_name=args.dataset_name,
			batch_size=args.batch_size,
			data_dir=args.data_dir,
			num_workers=args.num_workers,
		)
		reference_datamodule.setup(stage="fit")
		train_smiles = reference_datamodule.get_train_smiles()
		custom_ligand_paths = list(_iter_custom_ligand_paths(args.custom_ligand_sdf_dir))
		if not custom_ligand_paths:
			raise ValueError(f"No SDF files found in custom ligand directory: {args.custom_ligand_sdf_dir}")
		total_pockets_available = len(custom_ligand_paths)
		if args.num_pockets and args.num_pockets > 0:
			custom_ligand_paths = custom_ligand_paths[:args.num_pockets]
		print(f"[INFO] Generating from {len(custom_ligand_paths)} pocket(s) "
		      f"(of {total_pockets_available} SDFs available), {args.num_test_molecules} molecule(s) each")
	else:
		print("\n[INFO] Loading data from datamodule...")
		datamodule = get_datamodule(
			dataset_name=args.dataset_name,
			batch_size=args.batch_size,
			data_dir=args.data_dir,
			num_workers=args.num_workers,
		)
		datamodule.setup(stage="fit")
		batch = next(iter(datamodule.train_dataloader())).to(device)
		train_smiles = datamodule.get_train_smiles()

	custom_run_reports = []
	if args.custom_protein_pdb and args.custom_ligand_sdf_dir:
		for ligand_index, ligand_sdf_path in enumerate(custom_ligand_paths):
			ligand_id = Path(ligand_sdf_path).stem
			print(f"\n[INFO] Processing custom ligand {ligand_index + 1}/{len(custom_ligand_paths)}: {ligand_id}")
			batch, custom_stats = _build_single_custom_generation_batch(
				args.custom_protein_pdb,
				ligand_sdf_path,
				args.dataset_name,
				device,
			)
			print(f"[INFO] Custom input stats: {custom_stats}")
			batch = _select_num_test_molecules(batch, args.num_test_molecules, device)
			batch = batch.to(device)

			with torch.no_grad():
				mask = student_model.consistency_model.get_mask(batch)
				sampler = ConsistencySamplingAndEditing_DiffHopp(
					sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5,
					initial_timesteps=2, final_timesteps=args.T
				)
				sampling_sigmas = karras_schedule(args.T, 0.002, 80.0, 7.0, device)
				sampling_sigmas = reversed(sampling_sigmas)
				sample_results = sampler(student_model, batch, sampling_sigmas)
				generated_batch = sample_results[-1]
				generated_molecules = student_model.molecule_builder(generated_batch)

			try:
				protein_pos = batch['protein'].pos.cpu().numpy()
			except Exception:
				protein_pos = None
			generated_metrics, generated_molecule_details = _compute_generated_molecule_metrics(
				generated_molecules,
				train_smiles,
				protein_pos=protein_pos,
			)
			ligand_output_dir = os.path.join(args.output_dir, ligand_id)
			sdf_output = _write_valid_molecules_to_sdf(
				generated_molecules,
				generated_molecule_details,
				args.output_dir,
				group_name=ligand_id,
			)

			reward_results = {}
			if args.score_reward:
				reward_scorer = RewardModelScorer(args.reward_checkpoint_path)
				reward_scorer.model.to(device)
				valid_scores = []
				for idx, mol in enumerate(generated_molecules):
					if mol is None:
						reward_results[idx] = {"valid": False, "reason": "mol_is_none"}
						continue
					inspection = reward_scorer.inspect_molecule(mol)
					reward_results[idx] = inspection
					if inspection["predicted_pIC50"] is not None:
						valid_scores.append(inspection["predicted_pIC50"])
				# Inject predicted_pIC50 into each molecule's detail entry
				for idx, detail in enumerate(generated_molecule_details):
					detail["predicted_pIC50"] = reward_results.get(idx, {}).get("predicted_pIC50", None)
				# Sort high → low by predicted_pIC50 (nulls last)
				generated_molecule_details.sort(
					key=lambda d: d["predicted_pIC50"] if d["predicted_pIC50"] is not None else float("-inf"),
					reverse=True,
				)
			else:
				valid_scores = []
				for detail in generated_molecule_details:
					detail["predicted_pIC50"] = None

			custom_run_reports.append({
				"ligand_index": ligand_index,
				"ligand_id": ligand_id,
				"ligand_sdf_path": ligand_sdf_path,
				"num_molecules": len(generated_molecules),
				"num_test_molecules": args.num_test_molecules,
				"generated_molecule_metrics": generated_metrics,
				"generated_molecule_details": generated_molecule_details,
				"generated_molecule_sdf": sdf_output,
				"reward_results": reward_results,
				"predicted_pIC50_avg": (sum(valid_scores) / len(valid_scores)) if valid_scores else None,
				"predicted_pIC50_min": min(valid_scores) if valid_scores else None,
				"predicted_pIC50_max": max(valid_scores) if valid_scores else None,
			})

			print("\n=== Input Shapes ===")
			print(f"ligand.x: {tuple(batch['ligand'].x.shape)}")
			print(f"ligand.pos: {tuple(batch['ligand'].pos.shape)}")
			print(f"protein.x: {tuple(batch['protein'].x.shape)}")
			print(f"protein.pos: {tuple(batch['protein'].pos.shape)}")
			print(f"mask: {tuple(mask.shape)}, true_count={int(mask.sum().item())}")
			print(f"valid_sdf_written: {sdf_output['written_count']}")
			print(f"valid_sdf_dir: {sdf_output['generated_dir']}")
			print("\n=== Generated Molecule Metrics ===")
			for metric_name, metric_value in generated_metrics.items():
				print(f"{metric_name}: {metric_value}")

		report_path = os.path.join(args.output_dir, f"inspection_report.json")
		report = {
			"timestamp": run_stamp,
			"checkpoint_path": args.ckpt,
			"reward_checkpoint_path": args.reward_checkpoint_path,
			"num_test_molecules": args.num_test_molecules,
			"custom_ligand_reports": custom_run_reports,
			"device": str(device),
		}
		with open(report_path, "w") as f:
			json.dump(report, f, indent=2, default=str)
		print(f"\n[INFO] Report saved to: {report_path}")
		return

	batch = _select_num_test_molecules(batch, args.num_test_molecules, device)
	batch = batch.to(device)

	with torch.no_grad():
		mask = student_model.consistency_model.get_mask(batch)
		sampler = ConsistencySamplingAndEditing_DiffHopp(
			sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5,
			initial_timesteps=2, final_timesteps=args.T
		)
		sampling_sigmas = karras_schedule(args.T, 0.002, 80.0, 7.0, device)
		sampling_sigmas = reversed(sampling_sigmas)
		sample_results = sampler(student_model, batch, sampling_sigmas)
		generated_batch = sample_results[-1]
		generated_molecules = student_model.molecule_builder(generated_batch)

	try:
		protein_pos = batch['protein'].pos.cpu().numpy()
	except Exception:
		protein_pos = None
	generated_metrics, generated_molecule_details = _compute_generated_molecule_metrics(
		generated_molecules,
		train_smiles,
		protein_pos=protein_pos,
	)
	sdf_output = _write_valid_molecules_to_sdf(
		generated_molecules,
		generated_molecule_details,
		args.output_dir,
		group_name=None,
	)

	print("\n=== Input Shapes ===")
	print(f"ligand.x: {tuple(batch['ligand'].x.shape)}")
	print(f"ligand.pos: {tuple(batch['ligand'].pos.shape)}")
	print(f"protein.x: {tuple(batch['protein'].x.shape)}")
	print(f"protein.pos: {tuple(batch['protein'].pos.shape)}")
	print(f"ligand.x dtype: {batch['ligand'].x.dtype}")
	print(f"protein.x dtype: {batch['protein'].x.dtype}")
	print(f"mask: {tuple(mask.shape)}, true_count={int(mask.sum().item())}")



	print("\n=== Generated Molecules ===")
	print(f"num_molecules: {len(generated_molecules)}")
	print(f"valid_sdf_written: {sdf_output['written_count']}")
	print(f"valid_sdf_dir: {sdf_output['generated_dir']}")
	print("\n=== Generated Molecule Metrics ===")
	for metric_name, metric_value in generated_metrics.items():
		print(f"{metric_name}: {metric_value}")
	
	reward_results = {}
	if args.score_reward:
		print("\n[INFO] Scoring molecules with reward model...")
		reward_scorer = RewardModelScorer(args.reward_checkpoint_path)
		reward_scorer.model.to(device)
		
		valid_scores = []
		for idx, mol in enumerate(generated_molecules):
			if mol is None:
				reward_results[idx] = {"valid": False, "reason": "mol_is_none"}
				continue
			inspection = reward_scorer.inspect_molecule(mol)
			reward_results[idx] = inspection
			if inspection["predicted_pIC50"] is not None:
				valid_scores.append(inspection["predicted_pIC50"])
		
		# Inject predicted_pIC50 into each molecule's detail entry
		for idx, detail in enumerate(generated_molecule_details):
			detail["predicted_pIC50"] = reward_results.get(idx, {}).get("predicted_pIC50", None)
		
		# Sort high → low by predicted_pIC50 (nulls last)
		generated_molecule_details.sort(
			key=lambda d: d["predicted_pIC50"] if d["predicted_pIC50"] is not None else float("-inf"),
			reverse=True,
		)
		
		print(f"predicted_pIC50_valid: {len(valid_scores)}/{len(generated_molecules)}")
		if valid_scores:
			print(f"predicted_pIC50_avg: {sum(valid_scores) / len(valid_scores):.6f}")
			print(f"predicted_pIC50_min: {min(valid_scores):.6f}")
			print(f"predicted_pIC50_max: {max(valid_scores):.6f}")
	else:
		print("predicted_pIC50: not requested")
		for detail in generated_molecule_details:
			detail["predicted_pIC50"] = None

	# Save results
	report_path = os.path.join(args.output_dir, f"inspection_report.json")
	report = {
		"timestamp": run_stamp,
		"checkpoint_path": args.ckpt,
		"reward_checkpoint_path": args.reward_checkpoint_path,
		"num_molecules": len(generated_molecules),
		"num_test_molecules": args.num_test_molecules,
		"generated_molecule_metrics": generated_metrics,
		"generated_molecule_details": generated_molecule_details,
		"generated_molecule_sdf": sdf_output,
		"reward_results": reward_results,
		"device": str(device),
	}
	with open(report_path, "w") as f:
		json.dump(report, f, indent=2, default=str)
	print(f"\n[INFO] Report saved to: {report_path}")

if __name__ == "__main__":
	main()