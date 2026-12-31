"""Project paths and the 24 circuits of the 2026 F1 calendar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CIRCUITS = DATA / "circuits"        # GPS outline of each circuit (bacinger/f1-circuits, MIT)
MODELS = ROOT / "models"

# Id → name shown to the user, in class order
NAMES = {
    "au-1953": "Albert Park (Melbourne)",
    "cn-2004": "Shanghai",
    "jp-1962": "Suzuka",
    "bh-2002": "Sakhir (Bahrain)",
    "sa-2021": "Jeddah",
    "us-2022": "Miami",
    "ca-1978": "Gilles-Villeneuve (Montreal)",
    "mc-1929": "Monaco",
    "es-1991": "Barcelona",
    "at-1969": "Red Bull Ring (Spielberg)",
    "gb-1948": "Silverstone",
    "be-1925": "Spa-Francorchamps",
    "hu-1986": "Hungaroring (Budapest)",
    "nl-1948": "Zandvoort",
    "it-1922": "Monza",
    "es-2026": "Madring (Madrid)",
    "az-2016": "Baku",
    "sg-2008": "Marina Bay (Singapore)",
    "us-2012": "Circuit of the Americas (Austin)",
    "mx-1962": "Hermanos Rodríguez (Mexico City)",
    "br-1940": "Interlagos (São Paulo)",
    "us-2023": "Las Vegas",
    "qa-2004": "Losail (Qatar)",
    "ae-2009": "Yas Marina (Abu Dhabi)",
}
F1_2026 = list(NAMES)
