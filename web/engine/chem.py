"""Single chemistry contract for curation, both learners and online requests."""

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

SCHEMA = "mol-v1"
ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14)
FP_BITS = 2048
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS, includeChirality=True)
MAX_LENGTH = 512


class Invalid(ValueError):
    """Stable rejection reason, safe to return without echoing the input."""


def parse(s):
    if not isinstance(s, str) or not s.strip():
        raise Invalid("empty")
    if len(s) > MAX_LENGTH:
        raise Invalid("too_long")
    s = s.strip()
    if not s.isascii() or not s.isprintable() or any(c.isspace() for c in s) or "|" in s:
        raise Invalid("invalid_text")
    if "." in s:
        raise Invalid("multiple_fragments")
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(s, params)
    if mol is None:
        raise Invalid("invalid_smiles")
    if not 2 <= mol.GetNumHeavyAtoms() <= 100 or mol.GetNumBonds() == 0:
        raise Invalid("atom_count")
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ELEMENTS:
            raise Invalid("element")
        if (
            a.GetNumRadicalElectrons()
            or a.GetIsotope()
            or a.GetAtomMapNum()
            or abs(a.GetFormalCharge()) > 2
        ):
            raise Invalid("atom_state")
    if any(b.GetBondTypeAsDouble() not in (1.0, 1.5, 2.0, 3.0) for b in mol.GetBonds()):
        raise Invalid("bond")
    key = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if len(key) > MAX_LENGTH:
        raise Invalid("too_long")
    return mol, key


def scaffold(mol):
    # One group for all acyclic structures, never one pseudo-scaffold per molecule.
    return MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "<acyclic>"


def fingerprint(mol):
    return FP.GetFingerprintAsNumPy(mol)


def _onehot(i, n):
    return [float(i == j) for j in range(n)]


NODE_DIM = len(ELEMENTS) + 6 + 5 + 5 + 3 + 3
EDGE_DIM = 4 + 2 + 4


def graph(mol):
    nodes = []
    for a in mol.GetAtoms():
        stereo = a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else ""
        nodes.append(
            _onehot(ELEMENTS.index(a.GetAtomicNum()), len(ELEMENTS))
            + _onehot(min(5, a.GetDegree()), 6)
            + _onehot(a.GetFormalCharge() + 2, 5)
            + _onehot(min(4, a.GetTotalNumHs()), 5)
            + [
                a.GetIsAromatic(),
                a.IsInRing(),
                a.GetHybridization() == Chem.HybridizationType.SP2,
            ]
            + [stereo == "R", stereo == "S", not stereo]
        )
    edges, bonds = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.extend(((i, j), (j, i)))
        attr = _onehot((1.0, 1.5, 2.0, 3.0).index(b.GetBondTypeAsDouble()), 4)
        attr += [b.GetIsConjugated(), b.IsInRing()]
        attr += _onehot(min(int(b.GetStereo()), 3), 4)
        bonds.extend((attr, attr))
    return (
        np.array(nodes, np.float32),
        np.array(edges, np.int64).T,
        np.array(bonds, np.float32),
    )
