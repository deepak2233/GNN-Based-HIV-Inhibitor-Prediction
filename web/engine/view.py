"""Render canonical structures. 3D is an illustrative conformer only."""

import base64

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdDistGeom, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from .chem import parse


def geometry(mol):
    if mol.GetNumHeavyAtoms() > 48:
        return None
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 8
    params.numThreads = 1
    params.timeout = 1
    with rdBase.BlockLogs():
        full = Chem.AddHs(mol)
        try:
            if rdDistGeom.EmbedMolecule(full, params) < 0:
                return None
            xyz = full.GetConformer().GetPositions()
            xyz -= xyz.mean(axis=0)
            _, _, axis = np.linalg.svd(xyz, full_matrices=False)
            xyz = xyz @ axis.T
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            return None
    if not np.isfinite(xyz).all():
        return None
    return dict(
        atoms=[a.GetSymbol() for a in full.GetAtoms()],
        xyz=xyz.round(4).tolist(),
        bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in full.GetBonds()],
    )


def describe(key, spatial=False):
    mol, _ = parse(key)
    drawer = rdMolDraw2D.MolDraw2DSVG(510, 300)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = base64.b64encode(drawer.GetDrawingText().encode()).decode("ascii")
    return dict(
        formula=rdMolDescriptors.CalcMolFormula(mol),
        mass=round(Descriptors.MolWt(mol), 2),
        logp=round(Descriptors.MolLogP(mol), 2),
        tpsa=round(Descriptors.TPSA(mol), 1),
        hbd=rdMolDescriptors.CalcNumHBD(mol),
        hba=rdMolDescriptors.CalcNumHBA(mol),
        rings=rdMolDescriptors.CalcNumRings(mol),
        atoms=mol.GetNumHeavyAtoms(),
        svg=svg,
        geometry=geometry(mol) if spatial else None,
    )
