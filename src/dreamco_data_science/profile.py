"""Deterministic, dependency-free data profiling and schema validation."""
from __future__ import annotations
from dataclasses import asdict,dataclass
import hashlib,hmac,json,math
from typing import Any,Iterable
SCHEMA="dreamco.buddy_envelope.v1"
@dataclass(frozen=True)
class DatasetProfile:
    row_count:int
    column_count:int
    columns:dict[str,dict[str,Any]]
    duplicate_rows:int
    schema_sha256:str
@dataclass(frozen=True)
class BuddyEnvelope:
    task_id:str;target_repository:str;objective:str;issued_at:str;inputs:dict[str,Any];signature:str="";schema:str=SCHEMA
def _canonical(e:BuddyEnvelope)->bytes:
    d=asdict(e);d.pop("signature",None);return json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def sign_envelope(e:BuddyEnvelope,key:bytes)->BuddyEnvelope:
    if not key:raise ValueError("HMAC key is required")
    return BuddyEnvelope(**{**asdict(e),"signature":hmac.new(key,_canonical(e),hashlib.sha256).hexdigest()})
def verify_envelope(e:BuddyEnvelope,key:bytes,repo:str)->bool:
    if not key or e.schema!=SCHEMA or e.target_repository!=repo:return False
    return hmac.compare_digest(hmac.new(key,_canonical(e),hashlib.sha256).hexdigest(),e.signature)
def _kind(values:list[Any])->str:
    present=[v for v in values if v is not None]
    if not present:return "unknown"
    if all(isinstance(v,bool) for v in present):return "boolean"
    if all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in present):return "numeric"
    if all(isinstance(v,str) for v in present):return "string"
    return "mixed"
def profile_rows(rows:Iterable[dict[str,Any]])->DatasetProfile:
    data=list(rows)
    if any(not isinstance(row,dict) for row in data):raise ValueError("Every row must be an object")
    keys=sorted({str(k) for row in data for k in row})
    columns={}
    for key in keys:
        values=[row.get(key) for row in data];present=[v for v in values if v is not None]
        numeric=[float(v) for v in present if isinstance(v,(int,float)) and not isinstance(v,bool)]
        columns[key]={"kind":_kind(values),"missing_count":len(values)-len(present),"missing_rate":(len(values)-len(present))/len(data) if data else 0.0,"distinct_count":len({json.dumps(v,sort_keys=True,default=str) for v in present}),"numeric_min":min(numeric) if numeric else None,"numeric_max":max(numeric) if numeric else None}
    hashes=[hashlib.sha256(json.dumps(row,sort_keys=True,default=str,separators=(",",":")).encode()).hexdigest() for row in data]
    schema_hash=hashlib.sha256(json.dumps({k:v["kind"] for k,v in columns.items()},sort_keys=True).encode()).hexdigest()
    return DatasetProfile(len(data),len(keys),columns,len(hashes)-len(set(hashes)),schema_hash)
def validate_required_columns(rows:Iterable[dict[str,Any]],required:set[str])->list[str]:
    data=list(rows);present={str(k) for row in data for k in row}
    return sorted(required-present)
