"""Laden von Detektorgeometrie (config.json) und Kalibrierdatei (JSON)."""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_geometry(path=None):
    """Diodenpositionen, Kristallmasse und Schwaechungskoeffizient aus config.json (neben diesem Skript)."""
    cfg = json.load(open(path or os.path.join(HERE, "config.json")))
    det = cfg["detectors"]
    return dict(
        pos=np.array([d["position"] for d in det], float),
        qe=np.array([d["qe"][0] for d in det], float),
        mu=cfg["material"]["mu"],
        w=cfg["crystal"]["width"], h=cfg["crystal"]["height"], L=cfg["crystal"]["length"],
    )


def load_cal(path):
    d = json.load(open(path))
    geom = dict(z_top=d["geom"]["z_top"], offset=tuple(d["geom"]["offset"]))
    if d["model"] == "volume_k":
        geom["kappa"] = d["geom"]["kappa"]
    if "rot" in d["geom"]:
        geom["rot"] = tuple(d["geom"]["rot"])
    if "corr" in d["geom"]:
        geom["corr"] = np.array(d["geom"]["corr"], float)
    cal = dict(model=d["model"], eta=np.array(d["eta"]), b=np.array(d["b"]), phi=np.array(d["phi"]),
               geom=geom, note=d.get("note", ""))
    if "sigma_m" in d:
        cal["sigma_m"] = d["sigma_m"]
    if "fano" in d:
        cal["fano"] = np.array(d["fano"])
    return cal
