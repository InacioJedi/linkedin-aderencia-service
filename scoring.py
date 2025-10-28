from typing import List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

EDUC_MAP = {"fundamental":1,"medio":2,"técnico":3,"tecnico":3,"tecnólogo":4,"tecnologo":4,"graduacao":5,"graduação":5,"bacharel":5,"licenciatura":5,"pos":6,"pós":6,"especializacao":6,"especialização":6,"mba":6,"mestrado":7,"doutorado":8,"phd":8}

def normalize_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.lower()
    s = re.sub(r"[\n\r\t]+", " ", s)
    s = re.sub(r"[^a-záàâãéèêíïóôõöúç0-9\s\-\+\.\#]", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

def parse_skill_list(s: str) -> List[str]:
    if not isinstance(s, str): return []
    import re as _re
    parts = _re.split(r"[;,/|]", s.lower())
    parts = [normalize_text(p).strip() for p in parts if p.strip()]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p); out.append(p)
    return out

def map_education(s: str) -> int:
    if not isinstance(s, str): return 0
    s_norm = normalize_text(s); best = 0
    for k, v in EDUC_MAP.items():
        if k in s_norm: best = max(best, v)
    return best

def compute_scores(df: pd.DataFrame, vacancy: Dict[str, Any], weights: Dict[str, float] = None) -> pd.DataFrame:
    default_weights = {"mandatory":0.45,"desired":0.15,"education":0.15,"experience":0.15,"semantic":0.10}
    if weights: default_weights.update(weights)
    w = default_weights

    mandatory = parse_skill_list(vacancy.get("mandatory_skills",""))
    desired = parse_skill_list(vacancy.get("desired_skills",""))
    min_edu_level = map_education(vacancy.get("education_req",""))
    min_years = float(vacancy.get("min_years",0) or 0)
    job_free_text = normalize_text(" ".join([str(vacancy.get("title","")), str(vacancy.get("observations","")), " ".join(mandatory), " ".join(desired)]))

    df = df.copy()
    for col, default in [("skills",""),("about",""),("education",""),("experience_years",0.0)]:
        if col not in df.columns: df[col]=default

    df["skills_list"] = df["skills"].apply(parse_skill_list)
    df["skills_norm"] = df["skills_list"].apply(lambda xs: " ".join(xs))
    df["about_norm"] = df["about"].apply(normalize_text)
    df["edu_level"] = df["education"].apply(map_education)
    df["experience_num"] = pd.to_numeric(df["experience_years"], errors="coerce").fillna(0.0)

    def coverage(lst, universe):
        if not universe: return 1.0
        s = set(lst); return sum(1 for x in universe if x in s)/len(universe)

    df["cov_mandatory"] = df["skills_list"].apply(lambda xs: coverage(xs, mandatory))
    df["cov_desired"] = df["skills_list"].apply(lambda xs: coverage(xs, desired))

    def edu_score(level, min_level):
        if min_level <= 0: return 1.0
        if level >= min_level: return min(1.0, 0.8 + 0.05*(level-min_level))
        return max(0.0, 0.6 - 0.2*(min_level-level))

    df["edu_score"] = df["edu_level"].apply(lambda lv: edu_score(lv, min_edu_level))

    def exp_score(years, miny):
        y = max(0.0, years)
        if miny <= 0: return min(1.0, y/5.0)
        if y == 0: return 0.0
        ratio = y/miny
        if ratio >= 2.0: return 1.0
        if ratio >= 1.0: return 0.5 + 0.5*(ratio-1.0)
        return 0.5*(y/miny)

    df["exp_score"] = df["experience_num"].apply(lambda y: exp_score(y, min_years))

    corpus = [job_free_text] + (df["about_norm"] + " " + df["skills_norm"]).tolist()
    if len("".join(corpus).strip()) == 0:
        df["semantic"] = 0.0
    else:
        vectorizer = TfidfVectorizer(min_df=1, ngram_range=(1,2))
        X = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(X[0], X[1:]).flatten()
        sims = np.clip((sims - sims.min())/(sims.max()-sims.min()+1e-9), 0, 1)
        df["semantic"] = sims

    df["missing_any_mandatory"] = df["cov_mandatory"] < 1.0

    raw = (w["mandatory"]*df["cov_mandatory"] + w["desired"]*df["cov_desired"] + w["education"]*df["edu_score"] + w["experience"]*df["exp_score"] + w["semantic"]*df["semantic"])
    penalty = np.where(df["missing_any_mandatory"], 0.15, 0.0)
    df["final_score"] = np.clip(raw - penalty, 0.0, 1.0)
    df["final_percent"] = (df["final_score"]*100).round(1)

    def explain(row):
        missing = [m for m in mandatory if m not in set(row["skills_list"])] if mandatory else []
        present_desired = [d for d in desired if d in set(row["skills_list"])]
        parts = []
        parts.append(f"Cobertura de obrigatórios: {int(round(100*row['cov_mandatory']))}%")
        if missing: parts.append("Faltando: " + ", ".join(missing[:6]) + ("..." if len(missing)>6 else ""))
        parts.append(f"Cobertura de desejáveis: {int(round(100*row['cov_desired']))}%")
        parts.append(f"Escolaridade: nível {row['edu_level']} vs mínimo {min_edu_level}")
        parts.append(f"Experiência: {row['experience_num']} anos vs mínimo {min_years}")
        parts.append(f"Similaridade textual: {int(round(100*row['semantic']))}%")
        if present_desired: parts.append("Destaques: " + ", ".join(present_desired[:6]) + ("..." if len(present_desired)>6 else ""))
        if row['missing_any_mandatory']: parts.append("Penalização aplicada por faltar conhecimento obrigatório.")
        return " | ".join(parts)

    df["explanation"] = df.apply(explain, axis=1)
    return df
