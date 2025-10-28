from fastapi import FastAPI, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd
import io, json
from scoring import compute_scores

app = FastAPI(title="Aderência de Perfis à Vaga")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/score", response_class=JSONResponse)
async def score(
    education_req: str = Form("Graduação"),
    desired_skills: str = Form(""),
    mandatory_skills: str = Form(""),
    min_years: float = Form(0.0),
    observations: str = Form(""),
    title: str = Form(""),
    dataset: UploadFile = None,
):
    if dataset is None:
        return JSONResponse({"error": "Envie um dataset CSV ou JSON."}, status_code=400)

    content = await dataset.read()
    name = dataset.filename or "dataset"

    try:
        if name.lower().endswith(".json"):
            import json as _json
            records = _json.loads(content.decode("utf-8"))
            df = pd.DataFrame(records)
        else:
            import io as _io
            df = pd.read_csv(_io.BytesIO(content))
    except Exception as e:
        return JSONResponse({"error": f"Falha ao ler dataset: {e}"}, status_code=400)

    vacancy = {
        "education_req": education_req,
        "desired_skills": desired_skills,
        "mandatory_skills": mandatory_skills,
        "min_years": min_years,
        "observations": observations,
        "title": title,
    }

    scored = compute_scores(df, vacancy)
    top5 = scored.sort_values("final_percent", ascending=False).head(5)
    out = top5[["name","profile_url","final_percent","explanation"]].fillna("").to_dict(orient="records")
    return JSONResponse({"top5": out})
