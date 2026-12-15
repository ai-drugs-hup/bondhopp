from pytorch_lightning.callbacks import ModelCheckpoint
from diffusion_hopping.data.dataset import CrossDockedDataModule
from diffusion_hopping.data.dataset.pdbbind.datamodule_consistency import PDBBindDataModule
from diffusion_hopping.data.featurization import ProteinLigandSimpleFeaturization
from diffusion_hopping.data.filter import QEDThresholdFilter
from diffusion_hopping.model.enum import Architecture, Parametrization
from diffusion_hopping.model.consistency_lightning import ConsistencyDiffusionHoppingModel
import math
import os


def _rank_zero_print(*args, **kwargs):
    """Print only on the main DDP process to avoid 4x-duplicated setup logs."""
    if os.environ.get("LOCAL_RANK", "0") == "0":
        print(*args, **kwargs)

def get_data_module_choices():
    choices = ["pdbbind", "crossdocked", "pdbbind_egfr_finetune", "pdbbind_full"]
    choices += [f"{c}_filtered" for c in choices]
    choices += [f"{c}_full" for c in choices]
    # cleaned pdbbind sets (bonds re-sourced from mol2); same featurization as their base set
    choices += ["pdbbind_full_clean_recovered", "pdbbind_filtered_clean_recovered"]
    # all-atom pocket variant of the cleaned filtered set (10-dim atom one-hot, ~390 heavy atoms
    # per pocket instead of ~48 C-alphas). Built by pipelines/consistency/build_allatom_dataset.py.
    choices += ["pdbbind_filtered_clean_recovered_allatom",
                "pdbbind_filtered_clean_recovered_allatom8",
                # _rich: element(10) + amino acid(20) + is_backbone(1) = 31-dim, the featurisation
                # MolPilot and MolCRAFT reach crystal parity with. _allatom8 is element only.
                "pdbbind_filtered_clean_recovered_rich"]
    choices += ["crossdocked_allatom8"]
    # EGFR 5CAV fine-tune: the same ligands as pdbbind_egfr_finetune, re-docked into 5CAV chain A.
    # The C-alpha set is processed from a raw tree (QED > 0.3 at processing time); the all-atom set
    # is spliced from it by build_allatom_dataset.py.
    choices += ["pdbbind_egfr5cav_filtered", "pdbbind_egfr5cav_filtered_allatom8"]
    return choices


def get_datamodule(dataset_name: str, 
                   batch_size: int = 32, 
                   data_dir: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
                   num_workers: int = 1,
                   tmp_dir: str = None,):
    if dataset_name not in get_data_module_choices():
        raise ValueError(f"Unknown dataset name {dataset_name}")
    """Create dataset with given name, e.g. crossdocked_filtered or pdbbind_filtered_full"""
    dataset_parts = dataset_name.split("_")
    if dataset_parts[0] == "crossdocked":
        _rank_zero_print("[+] Using CrossDocked dataset")
        dataset_constructor = CrossDockedDataModule
    elif dataset_parts[0] in ["pdbbind", "pbdbind"]:
        _rank_zero_print("[+] Using PDBBind dataset")
        dataset_constructor = PDBBindDataModule
    else:
        raise ValueError("Unknown dataset name")

    if dataset_name in ("pdbbind_filtered_clean_recovered_allatom",
                        "pdbbind_filtered_clean_recovered_allatom8",
                        "pdbbind_filtered_clean_recovered_rich",
                        "crossdocked_allatom8",
                        "pdbbind_egfr5cav_filtered_allatom8"):
        # All-atom pocket (protein_features=10). The `_allatom8` variant additionally keeps only
        # atoms within 8 A of a ligand heavy atom: the store's crop is RESIDUE-based, so a side
        # chain pointing away contributes atoms far outside 8 A that can neither clash with the
        # ligand nor inform its placement. That drops 43 % of the nodes (390 -> 222 per pocket)
        # without losing anything within the 8 A envelope, and it is what makes batch 4 fit. The stored .pt files were produced by splicing the
        # validated all-atom pocket store into the source set. PDBBind retains its mol2-recovered
        # ligand bonds; CrossDocked retains its existing ligand graphs. Only protein nodes change.
        #
        # WARNING: this pre_transform is NOT how the shipped .pt files were made, and it cannot
        # reproduce them. If the processed/*.pt are deleted, PyG will re-featurise from
        # processed_complexes and lose the shipped ligand/crop provenance (including PDBBind's
        # cleaned bond targets). Rebuild with
        # pipelines/consistency/build_allatom_dataset.py instead.
        pre_transform = ProteinLigandSimpleFeaturization(
            c_alpha_only=False, cutoff=8.0, mode="residue"
        )
        pre_filter = None
    elif dataset_name in ["pdbbind_egfr_finetune", "pdbbind_full", "pdbbind_full_clean_recovered",
                        "pdbbind_filtered_clean_recovered", "pdbbind_egfr_finetune_filtered"]:
        # c_alpha residue featurization (20-dim). pre_filter=None: the *_clean_recovered and the
        # *_finetune_filtered sets are already filtered/cleaned (collated .pt), so no QED re-filter.
        pre_transform = ProteinLigandSimpleFeaturization(
            c_alpha_only=True, cutoff=8.0, mode="residue"
        )
        pre_filter = None
    elif dataset_name == "pdbbind_egfr5cav_filtered":
        # C-alpha source set for the 5CAV all-atom build. Processed from a raw tree made by
        # pipelines/data/docking/build_pdbbind_layout_from_redock.py; the QED filter runs here.
        pre_transform = ProteinLigandSimpleFeaturization(
            c_alpha_only=True, cutoff=8.0, mode="residue"
        )
        pre_filter = QEDThresholdFilter(0.3)
    elif len(dataset_parts) == 1:
        pre_transform = ProteinLigandSimpleFeaturization(
            c_alpha_only=True, cutoff=8.0, mode="residue"
        )
        pre_filter = None
    elif len(dataset_parts) == 2:
        if dataset_parts[1] == "filtered":
            pre_transform = ProteinLigandSimpleFeaturization(
                c_alpha_only=True, cutoff=8.0, mode="residue"
            )
            pre_filter = QEDThresholdFilter(0.3)
        elif dataset_parts[1] == "full":
            pre_transform = ProteinLigandSimpleFeaturization(
                c_alpha_only=False, cutoff=8.0, mode="residue"
            )
            pre_filter = None
        else:
            raise ValueError("Unknown dataset name")
    elif len(dataset_parts) == 3:
        if dataset_parts[1] == "filtered" and dataset_parts[2] == "full":
            pre_transform = ProteinLigandSimpleFeaturization(
                c_alpha_only=False, cutoff=8.0, mode="residue"
            )
            pre_filter = QEDThresholdFilter(0.3)
        else:
            raise ValueError("Unknown dataset name")
    else:
        raise ValueError("Unknown dataset name")

    dataset = dataset_constructor(
        f"{data_dir}/{dataset_name}", 
        pre_transform=pre_transform,
        pre_filter=pre_filter,
        batch_size=batch_size,
        val_batch_size=batch_size,
        test_batch_size=batch_size,
        num_workers=num_workers,
        tmp_dir=tmp_dir,
    )
    return dataset


def ema_decay_rate_schedule(
    num_timesteps: int, initial_ema_decay_rate: float = 0.95, initial_timesteps: int = 2
) -> float:
    """Implements the proposed EMA decay rate schedule.

    Parameters
    ----------
    num_timesteps : int
        Number of timesteps at the current point in training.
    initial_ema_decay_rate : float, default=0.95
        EMA rate at the start of training.
    initial_timesteps : int, default=2
        Timesteps at the start of training.

    Returns
    -------
    float
        EMA decay rate at the current point in training.
    """
    return math.exp(
        (initial_timesteps * math.log(initial_ema_decay_rate)) / num_timesteps
    )

def get_callbacks():
    val_checkpoint = ModelCheckpoint(
        filename="epoch={epoch}-step={step}-val_loss={loss/val:.3f}",
        monitor="loss/val",
        mode="min",
        auto_insert_metric_name=False,
    )
    latest_checkpoint = ModelCheckpoint(
        filename="latest-{epoch}-{step}",
        monitor="epoch",
        mode="max",
        every_n_train_steps=25000,
        save_top_k=-1,
    )
    return [val_checkpoint, latest_checkpoint]

def get_consistency_models(
    hidden_features=256,
    num_layers=6,
    joint_features=128,
    condition_on_fg=False,  # FG-conditioning hurt training.
    architecture=Architecture.GVP,
    lr=1e-4,
    T=150,
    edge_cutoff=(None, 5, 5),
    ligand_features=10,
    protein_features=20,
    attention=False,
    predict_bonds=False,
    num_bond_classes=5,
    bond_input=False,
):

    student_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    ema_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    teacher_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    
    return student_model, ema_model, teacher_model


def get_consistency_models_GVP(
    hidden_features=256,
    num_layers=6,
    joint_features=128,
    condition_on_fg=False,
    architecture=Architecture.GVP,
    lr=1e-4,
    T=500,
    edge_cutoff=(None, 5, 5),
    ligand_features=10,
    protein_features=20,
    attention=True,
    predict_bonds=False,
    num_bond_classes=5,
    bond_input=False,
):

    student_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    ema_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    teacher_model = ConsistencyDiffusionHoppingModel(
        T=T,
        parametrization=Parametrization.EPS,
        lr=lr,
        clip_grad=True,
        condition_on_fg=condition_on_fg,
        x_norm=4.0,
        architecture=architecture,
        edge_cutoff=edge_cutoff,
        hidden_features=hidden_features,
        joint_features=joint_features,
        num_layers=num_layers,
        ligand_features=ligand_features,
        protein_features=protein_features,
        attention=attention,
        predict_bonds=predict_bonds,
        num_bond_classes=num_bond_classes,
        bond_input=bond_input,
    )

    
    return student_model, ema_model, teacher_model
