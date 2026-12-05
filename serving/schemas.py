"""Strict contract: all 30 known fields, nullable finite numeric values, bounded input."""
from pydantic import BaseModel, ConfigDict, Field, field_validator
import math
FEATURES=('mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness', 'mean_compactness', 'mean_concavity', 'mean_concave_points', 'mean_symmetry', 'mean_fractal_dimension', 'radius_error', 'texture_error', 'perimeter_error', 'area_error', 'smoothness_error', 'compactness_error', 'concavity_error', 'concave_points_error', 'symmetry_error', 'fractal_dimension_error', 'worst_radius', 'worst_texture', 'worst_perimeter', 'worst_area', 'worst_smoothness', 'worst_compactness', 'worst_concavity', 'worst_concave_points', 'worst_symmetry', 'worst_fractal_dimension')
class PredictionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    record_id: str=Field(min_length=1,max_length=80)
    features: dict[str, float|None]
    @field_validator('features',mode='before')
    @classmethod
    def validate_features(cls,v):
        if not isinstance(v,dict) or set(v)!=set(FEATURES):
            raise ValueError('exactly the 30 documented feature keys are required')
        for k,x in v.items():
            if x is None: continue
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 or x>1e6:
                raise ValueError(f'{k}: expected a finite nonnegative number <= 1000000 or null')
        if all(x is None for x in v.values()): raise ValueError('at least one observation is required')
        return v
class PredictionResponse(BaseModel):
    record_id:str
    malignant_score:float
    flag_for_review:bool
    threshold:float
    model_version:str
    warnings:list[str]
