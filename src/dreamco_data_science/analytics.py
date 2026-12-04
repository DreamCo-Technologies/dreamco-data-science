from math import isfinite
from statistics import mean, median
def validate_numeric(values):
    if not values: raise ValueError("dataset must not be empty")
    if any(not isfinite(float(v)) for v in values): raise ValueError("observations must be finite")
    return [float(v) for v in values]
def summarize(values):
    data=validate_numeric(values)
    return {"count":len(data),"mean":mean(data),"median":median(data),"min":min(data),"max":max(data)}
