"""Catálogo canónico de equipos y alias por fuente para las 4 ligas MVP de Fútbol.

Cubre clubes de Premier League, LaLiga, Bundesliga y Serie A desde 2014/15 hasta 2026/27.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class ClubInfo:
    canonical: str
    country: str
    clubelo: str
    aliases: tuple[str, ...] = ()


CLUB_CATALOG: tuple[ClubInfo, ...] = (
    # ==================== ENGLAND (Premier League) ====================
    ClubInfo("Arsenal", "England", "Arsenal"),
    ClubInfo("Aston Villa", "England", "AstonVilla"),
    ClubInfo("Bournemouth", "England", "Bournemouth", ("AFC Bournemouth",)),
    ClubInfo("Brentford", "England", "Brentford"),
    ClubInfo("Brighton", "England", "Brighton", ("Brighton & Hove Albion", "Brighton and Hove Albion")),
    ClubInfo("Burnley", "England", "Burnley"),
    ClubInfo("Cardiff", "England", "Cardiff", ("Cardiff City",)),
    ClubInfo("Chelsea", "England", "Chelsea"),
    ClubInfo("Coventry", "England", "Coventry", ("Coventry City",)),
    ClubInfo("Crystal Palace", "England", "CrystalPalace"),
    ClubInfo("Everton", "England", "Everton"),
    ClubInfo("Fulham", "England", "Fulham"),
    ClubInfo("Huddersfield", "England", "Huddersfield", ("Huddersfield Town",)),
    ClubInfo("Hull", "England", "Hull", ("Hull City",)),
    ClubInfo("Ipswich", "England", "Ipswich", ("Ipswich Town",)),
    ClubInfo("Leeds", "England", "Leeds", ("Leeds United",)),
    ClubInfo("Leicester", "England", "Leicester", ("Leicester City",)),
    ClubInfo("Liverpool", "England", "Liverpool"),
    ClubInfo("Luton", "England", "Luton", ("Luton Town",)),
    ClubInfo("Manchester City", "England", "ManCity", ("Man City",)),
    ClubInfo("Manchester United", "England", "ManUnited", ("Man United", "Man Utd")),
    ClubInfo("Middlesbrough", "England", "Middlesbrough"),
    ClubInfo("Newcastle United", "England", "Newcastle", ("Newcastle",)),
    ClubInfo("Norwich", "England", "Norwich", ("Norwich City",)),
    ClubInfo("Nottingham Forest", "England", "Forest", ("Nott'm Forest",)),
    ClubInfo("QPR", "England", "QPR", ("Queens Park Rangers",)),
    ClubInfo("Sheffield United", "England", "SheffieldUnited", ("Sheffield Utd",)),
    ClubInfo("Southampton", "England", "Southampton"),
    ClubInfo("Stoke", "England", "Stoke", ("Stoke City",)),
    ClubInfo("Sunderland", "England", "Sunderland", ("Sunderland AFC",)),
    ClubInfo("Swansea", "England", "Swansea", ("Swansea City",)),
    ClubInfo("Tottenham", "England", "Tottenham", ("Tottenham Hotspur", "Spurs")),
    ClubInfo("Watford", "England", "Watford"),
    ClubInfo("West Brom", "England", "WestBrom", ("West Bromwich Albion",)),
    ClubInfo("West Ham", "England", "WestHam", ("West Ham United",)),
    ClubInfo("Wolverhampton Wanderers", "England", "Wolves", ("Wolves", "Wolverhampton")),

    # ==================== SPAIN (LaLiga) ====================
    ClubInfo("Alaves", "Spain", "Alaves", ("Deportivo Alaves", "Alavés")),
    ClubInfo("Almeria", "Spain", "Almeria", ("Almería", "UD Almeria")),
    ClubInfo("Athletic Club", "Spain", "Bilbao", ("Ath Bilbao", "Athletic Bilbao", "Athletic")),
    ClubInfo("Atletico Madrid", "Spain", "Atletico", ("Ath Madrid", "Atlético Madrid", "Atlético de Madrid", "Atletico de Madrid")),
    ClubInfo("Barcelona", "Spain", "Barcelona", ("FC Barcelona",)),
    ClubInfo("Cadiz", "Spain", "Cadiz", ("Cádiz",)),
    ClubInfo("Celta Vigo", "Spain", "Celta", ("Celta", "RC Celta", "RC Celta de Vigo", "Celta de Vigo")),
    ClubInfo("Cordoba", "Spain", "Cordoba", ("Córdoba",)),
    ClubInfo("Deportivo La Coruna", "Spain", "Depor", ("La Coruna", "Deportivo", "RC Deportivo", "RC Deportivo de A Coruna", "Deportivo de A Coruna")),
    ClubInfo("Eibar", "Spain", "Eibar", ("SD Eibar",)),
    ClubInfo("Elche", "Spain", "Elche", ("Elche CF",)),
    ClubInfo("Espanyol", "Spain", "Espanyol", ("Espanol", "RCD Espanyol", "RCD Espanyol de Barcelona", "Espanyol Barcelona")),
    ClubInfo("Getafe", "Spain", "Getafe", ("Getafe CF",)),
    ClubInfo("Girona", "Spain", "Girona", ("Girona FC",)),
    ClubInfo("Granada", "Spain", "Granada", ("Granada CF",)),
    ClubInfo("Huesca", "Spain", "Huesca", ("SD Huesca",)),
    ClubInfo("Las Palmas", "Spain", "LasPalmas", ("UD Las Palmas",)),
    ClubInfo("Leganes", "Spain", "Leganes", ("Leganés", "CD Leganes")),
    ClubInfo("Levante", "Spain", "Levante", ("Levante UD",)),
    ClubInfo("Malaga", "Spain", "Malaga", ("Málaga",)),
    ClubInfo("Mallorca", "Spain", "Mallorca", ("RCD Mallorca",)),
    ClubInfo("Osasuna", "Spain", "Osasuna", ("CA Osasuna",)),
    ClubInfo("Racing Santander", "Spain", "Santander", ("R. Racing Club", "Racing Club", "Real Racing Club", "Racing de Santander", "Real Racing Club de Santander")),
    ClubInfo("Rayo Vallecano", "Spain", "RayoVallecano", ("Vallecano",)),
    ClubInfo("Real Betis", "Spain", "Betis", ("Betis", "Real Betis Seville", "Real Betis Balompie", "Real Betis Balompié")),
    ClubInfo("Real Madrid", "Spain", "RealMadrid"),
    ClubInfo("Real Oviedo", "Spain", "Oviedo", ("Oviedo",)),
    ClubInfo("Real Sociedad", "Spain", "Sociedad", ("Sociedad", "Real Sociedad San Sebastian")),
    ClubInfo("Real Valladolid", "Spain", "Valladolid", ("Valladolid",)),
    ClubInfo("Sevilla", "Spain", "Sevilla", ("Sevilla FC",)),
    ClubInfo("Sporting Gijon", "Spain", "Gijon", ("Sp Gijon", "Gijon")),
    ClubInfo("Valencia", "Spain", "Valencia", ("Valencia CF",)),
    ClubInfo("Villarreal", "Spain", "Villarreal", ("Villarreal CF",)),

    # ==================== GERMANY (Bundesliga) ====================
    ClubInfo("Arminia Bielefeld", "Germany", "Bielefeld", ("Bielefeld",)),
    ClubInfo("Augsburg", "Germany", "Augsburg", ("FC Augsburg",)),
    ClubInfo("Bayer Leverkusen", "Germany", "Leverkusen", ("Leverkusen",)),
    ClubInfo("Bayern Munich", "Germany", "Bayern", ("Bayern Munchen", "FC Bayern Munich")),
    ClubInfo("Bochum", "Germany", "Bochum", ("VfL Bochum",)),
    ClubInfo("Borussia Dortmund", "Germany", "Dortmund", ("Dortmund",)),
    ClubInfo("Borussia M.Gladbach", "Germany", "Gladbach", ("M'gladbach", "Monchengladbach", "Borussia Monchengladbach")),
    ClubInfo("Darmstadt", "Germany", "Darmstadt", ("SV Darmstadt 98", "Darmstadt 98")),
    ClubInfo("Eintracht Frankfurt", "Germany", "Frankfurt", ("Ein Frankfurt",)),
    ClubInfo("Elversberg", "Germany", "Elversberg", ("SV 07 Elversberg", "SV Elversberg")),
    ClubInfo("FC Cologne", "Germany", "Koeln", ("FC Koln", "1. FC Koln", "Koln", "Cologne")),
    ClubInfo("Fortuna Duesseldorf", "Germany", "Duesseldorf", ("Fortuna Dusseldorf", "Dusseldorf")),
    ClubInfo("Freiburg", "Germany", "Freiburg", ("SC Freiburg",)),
    ClubInfo("Greuther Fuerth", "Germany", "Fuerth", ("Greuther Furth", "SpVgg Greuther Furth")),
    ClubInfo("Hamburger SV", "Germany", "Hamburg", ("Hamburg",)),
    ClubInfo("Hannover 96", "Germany", "Hannover", ("Hannover",)),
    ClubInfo("Heidenheim", "Germany", "Heidenheim", ("1. FC Heidenheim", "FC Heidenheim")),
    ClubInfo("Hertha Berlin", "Germany", "Hertha", ("Hertha", "Hertha BSC")),
    ClubInfo("Hoffenheim", "Germany", "Hoffenheim", ("TSG Hoffenheim",)),
    ClubInfo("Holstein Kiel", "Germany", "Kiel", ("Kiel",)),
    ClubInfo("Ingolstadt", "Germany", "Ingolstadt", ("FC Ingolstadt 04",)),
    ClubInfo("Mainz 05", "Germany", "Mainz", ("Mainz", "FSV Mainz 05")),
    ClubInfo("Nuernberg", "Germany", "Nuernberg", ("Nurnberg", "1. FC Nurnberg")),
    ClubInfo("Paderborn", "Germany", "Paderborn", ("SC Paderborn 07",)),
    ClubInfo("RasenBallsport Leipzig", "Germany", "RBLeipzig", ("RB Leipzig", "Leipzig")),
    ClubInfo("Schalke 04", "Germany", "Schalke", ("FC Schalke 04",)),
    ClubInfo("St. Pauli", "Germany", "StPauli", ("St Pauli", "FC St. Pauli")),
    ClubInfo("Union Berlin", "Germany", "UnionBerlin", ("1. FC Union Berlin",)),
    ClubInfo("VfB Stuttgart", "Germany", "Stuttgart", ("Stuttgart",)),
    ClubInfo("Werder Bremen", "Germany", "Werder", ("Bremen",)),
    ClubInfo("Wolfsburg", "Germany", "Wolfsburg", ("VfL Wolfsburg",)),

    # ==================== ITALY (Serie A) ====================
    ClubInfo("AC Milan", "Italy", "Milan", ("Milan",)),
    ClubInfo("Atalanta", "Italy", "Atalanta", ("Atalanta BC",)),
    ClubInfo("Benevento", "Italy", "Benevento"),
    ClubInfo("Bologna", "Italy", "Bologna", ("Bologna FC 1909",)),
    ClubInfo("Brescia", "Italy", "Brescia"),
    ClubInfo("Cagliari", "Italy", "Cagliari", ("Cagliari Calcio",)),
    ClubInfo("Carpi", "Italy", "Carpi"),
    ClubInfo("Cesena", "Italy", "Cesena"),
    ClubInfo("Chievo", "Italy", "Chievo", ("Chievo Verona",)),
    ClubInfo("Como", "Italy", "Como", ("Como 1907",)),
    ClubInfo("Cremonese", "Italy", "Cremonese"),
    ClubInfo("Crotone", "Italy", "Crotone"),
    ClubInfo("Empoli", "Italy", "Empoli"),
    ClubInfo("Fiorentina", "Italy", "Fiorentina", ("ACF Fiorentina",)),
    ClubInfo("Frosinone", "Italy", "Frosinone", ("Frosinone Calcio",)),
    ClubInfo("Genoa", "Italy", "Genoa", ("Genoa CFC",)),
    ClubInfo("Hellas Verona", "Italy", "Verona", ("Verona",)),
    ClubInfo("Inter", "Italy", "Inter", ("Internazionale", "Inter Milan", "Inter Milano")),
    ClubInfo("Juventus", "Italy", "Juventus", ("Juventus Turin",)),
    ClubInfo("Lazio", "Italy", "Lazio", ("Lazio Rome",)),
    ClubInfo("Lecce", "Italy", "Lecce", ("US Lecce",)),
    ClubInfo("Monza", "Italy", "Monza", ("AC Monza",)),
    ClubInfo("Napoli", "Italy", "Napoli", ("SSC Napoli",)),
    ClubInfo("Palermo", "Italy", "Palermo"),
    ClubInfo("Parma", "Italy", "Parma", ("Parma Calcio 1913", "Parma Calcio")),
    ClubInfo("Pescara", "Italy", "Pescara"),
    ClubInfo("Pisa", "Italy", "Pisa"),
    ClubInfo("Roma", "Italy", "Roma", ("AS Roma",)),
    ClubInfo("Salernitana", "Italy", "Salernitana"),
    ClubInfo("Sampdoria", "Italy", "Sampdoria"),
    ClubInfo("Sassuolo", "Italy", "Sassuolo", ("Sassuolo Calcio",)),
    ClubInfo("SPAL", "Italy", "SPAL", ("Spal", "SPAL 2013")),
    ClubInfo("Spezia", "Italy", "Spezia"),
    ClubInfo("Torino", "Italy", "Torino", ("Torino FC",)),
    ClubInfo("Udinese", "Italy", "Udinese", ("Udinese Calcio",)),
    ClubInfo("Venezia", "Italy", "Venezia", ("Venezia FC",)),
)


def normalize_key(name: str) -> str:
    """Normaliza tildes, puntuación y espacios para emparejar alias de clubes."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _build_lookup() -> dict[str, ClubInfo]:
    lookup: dict[str, ClubInfo] = {}
    for club in CLUB_CATALOG:
        candidates = (club.canonical, club.clubelo, *club.aliases)
        for cand in candidates:
            lookup[normalize_key(cand)] = club
    return lookup


CLUB_LOOKUP: dict[str, ClubInfo] = _build_lookup()
CLUB_BY_CANONICAL: dict[str, ClubInfo] = {c.canonical: c for c in CLUB_CATALOG}


def resolve_club(raw_name: str) -> ClubInfo | None:
    """Resuelve un nombre crudo de cualquier fuente a su ClubInfo canónico."""
    key = normalize_key(raw_name)
    if key in CLUB_LOOKUP:
        return CLUB_LOOKUP[key]
    cleaned = re.sub(
        r"\b(fc|cf|sc|sv|ud|cd|rcd|rc|ca|ac|as|us|ss|ssc|acf|cfc|afc|bc|uc|sd|spvgg|bv|vfl|vfb|tsg|fsv|calcio|balompie|1|04|05|07|96|98|1846|1848|1893|1899|1907|1909|1913)\b",
        "",
        key,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return CLUB_LOOKUP.get(cleaned)


def canonical_team_name(raw_name: str) -> str:
    """Retorna el nombre canónico si existe en catálogo, o el texto limpio si es nuevo."""
    club = resolve_club(raw_name)
    return club.canonical if club is not None else raw_name.strip()
