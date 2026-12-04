import json

from harness.dict.ingest import ingest_csv
from harness.dict.model import load_dictionary

from .helpers import ROOT
from .registry import test


@test
def seer_dictionary_matches_ingest_contract():
    dictionary = load_dictionary(ROOT / "knowledge" / "seer_vars.json")
    assert len(dictionary.variables) == 168, len(dictionary.variables)
    rows = sum(len(v.domain.get("codes", [])) for v in dictionary.variables)
    assert rows >= 1100, rows
    sex = dictionary.find("Sex")
    assert sex is not None and sex.domain["values"] == ["1", "2", "9"]
    age = dictionary.find("Age_at_diagnosis")
    assert age is not None and age.aliases


@test
def csv_upload_produces_variables(tmp_path=None):
    path = ROOT / ".tmp" / "test_dict.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "name,label,type,codes\n"
        "stage_group,SEER stage group,categorical,1=Localized;2=Regional;3=Distant;9=Unknown\n"
        "tumor_mm,Tumor size in mm,numeric,\n",
        encoding="utf-8",
    )
    dictionary = ingest_csv(str(path))
    assert [v.sql_name for v in dictionary.variables] == ["stage_group", "tumor_mm"]
    stage = dictionary.find("stage_group")
    assert stage.domain["values"] == ["1", "2", "3", "9"]
