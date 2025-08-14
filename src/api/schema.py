from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from enum import Enum

class PredictionRequest(BaseModel):
    """Request schema for house price prediction"""
    
    # Numerical features
    LotFrontage: Optional[float] = Field(None, description="Linear feet of street connected to property")
    LotArea: int = Field(..., description="Lot size in square feet", gt=0)
    OverallQual: int = Field(..., description="Overall material and finish quality", ge=1, le=10)
    OverallCond: int = Field(..., description="Overall condition rating", ge=1, le=10)
    YearBuilt: int = Field(..., description="Original construction date", ge=1800, le=2100)
    YearRemodAdd: int = Field(..., description="Remodel date", ge=1800, le=2100)
    MasVnrArea: Optional[float] = Field(None, description="Masonry veneer area in square feet")
    BsmtFinSF1: Optional[float] = Field(None, description="Type 1 finished square feet")
    BsmtFinSF2: Optional[float] = Field(None, description="Type 2 finished square feet")
    BsmtUnfSF: Optional[float] = Field(None, description="Unfinished square feet of basement")
    TotalBsmtSF: Optional[float] = Field(None, description="Total square feet of basement")
    FirstFlrSF: int = Field(..., description="First Floor square feet", alias="1stFlrSF", gt=0)
    SecondFlrSF: int = Field(0, description="Second floor square feet", alias="2ndFlrSF", ge=0)
    LowQualFinSF: int = Field(0, description="Low quality finished square feet", ge=0)
    GrLivArea: int = Field(..., description="Above grade living area square feet", gt=0)
    BsmtFullBath: int = Field(0, description="Basement full bathrooms", ge=0)
    BsmtHalfBath: int = Field(0, description="Basement half bathrooms", ge=0)
    FullBath: int = Field(..., description="Full bathrooms above grade", ge=0)
    HalfBath: int = Field(0, description="Half baths above grade", ge=0)
    BedroomAbvGr: int = Field(..., description="Number of bedrooms above basement level", ge=0)
    KitchenAbvGr: int = Field(..., description="Number of kitchens", ge=1)
    TotRmsAbvGrd: int = Field(..., description="Total rooms above grade", ge=1)
    Fireplaces: int = Field(0, description="Number of fireplaces", ge=0)
    GarageYrBlt: Optional[int] = Field(None, description="Year garage was built")
    GarageCars: int = Field(0, description="Size of garage in car capacity", ge=0)
    GarageArea: int = Field(0, description="Size of garage in square feet", ge=0)
    WoodDeckSF: int = Field(0, description="Wood deck area in square feet", ge=0)
    OpenPorchSF: int = Field(0, description="Open porch area in square feet", ge=0)
    EnclosedPorch: int = Field(0, description="Enclosed porch area in square feet", ge=0)
    ThreeSsnPorch: int = Field(0, description="Three season porch area", alias="3SsnPorch", ge=0)
    ScreenPorch: int = Field(0, description="Screen porch area in square feet", ge=0)
    PoolArea: int = Field(0, description="Pool area in square feet", ge=0)
    MiscVal: int = Field(0, description="Value of miscellaneous feature", ge=0)
    MoSold: int = Field(..., description="Month Sold", ge=1, le=12)
    YrSold: int = Field(..., description="Year Sold", ge=2006, le=2030)
    
    # Categorical features (simplified - in real API you'd want enums for these)
    MSSubClass: Optional[str] = Field(None, description="The building class")
    MSZoning: Optional[str] = Field(None, description="The general zoning classification")
    Street: Optional[str] = Field("Pave", description="Type of road access")
    Alley: Optional[str] = Field(None, description="Type of alley access")
    LotShape: Optional[str] = Field("Reg", description="General shape of property")
    LandContour: Optional[str] = Field("Lvl", description="Flatness of the property")
    Utilities: Optional[str] = Field("AllPub", description="Type of utilities available")
    LotConfig: Optional[str] = Field("Inside", description="Lot configuration")
    LandSlope: Optional[str] = Field("Gtl", description="Slope of property")
    Neighborhood: str = Field(..., description="Physical locations within Ames city limits")
    Condition1: Optional[str] = Field("Norm", description="Proximity to main road or railroad")
    Condition2: Optional[str] = Field("Norm", description="Proximity to main road or railroad")
    BldgType: Optional[str] = Field("1Fam", description="Type of dwelling")
    HouseStyle: Optional[str] = Field("1Story", description="Style of dwelling")
    RoofStyle: Optional[str] = Field("Gable", description="Type of roof")
    RoofMatl: Optional[str] = Field("CompShg", description="Roof material")
    Exterior1st: Optional[str] = Field("VinylSd", description="Exterior covering on house")
    Exterior2nd: Optional[str] = Field("VinylSd", description="Exterior covering on house")
    MasVnrType: Optional[str] = Field(None, description="Masonry veneer type")
    ExterQual: Optional[str] = Field("TA", description="Exterior material quality")
    ExterCond: Optional[str] = Field("TA", description="Present condition of the material")
    Foundation: Optional[str] = Field("PConc", description="Type of foundation")
    BsmtQual: Optional[str] = Field(None, description="Height of the basement")
    BsmtCond: Optional[str] = Field(None, description="General condition of the basement")
    BsmtExposure: Optional[str] = Field(None, description="Walkout or garden level basement walls")
    BsmtFinType1: Optional[str] = Field(None, description="Quality of basement finished area")
    BsmtFinType2: Optional[str] = Field(None, description="Quality of second finished area")
    Heating: Optional[str] = Field("GasA", description="Type of heating")
    HeatingQC: Optional[str] = Field("Ex", description="Heating quality and condition")
    CentralAir: Optional[str] = Field("Y", description="Central air conditioning")
    Electrical: Optional[str] = Field("SBrkr", description="Electrical system")
    KitchenQual: Optional[str] = Field("TA", description="Kitchen quality")
    Functional: Optional[str] = Field("Typ", description="Home functionality rating")
    FireplaceQu: Optional[str] = Field(None, description="Fireplace quality")
    GarageType: Optional[str] = Field(None, description="Garage location")
    GarageFinish: Optional[str] = Field(None, description="Interior finish of the garage")
    GarageQual: Optional[str] = Field(None, description="Garage quality")
    GarageCond: Optional[str] = Field(None, description="Garage condition")
    PavedDrive: Optional[str] = Field("Y", description="Paved driveway")
    PoolQC: Optional[str] = Field(None, description="Pool quality")
    Fence: Optional[str] = Field(None, description="Fence quality")
    MiscFeature: Optional[str] = Field(None, description="Miscellaneous feature not covered in other categories")
    SaleType: Optional[str] = Field("WD", description="Type of sale")
    SaleCondition: Optional[str] = Field("Normal", description="Condition of sale")
    
    @validator('YearRemodAdd')
    def validate_remodel_year(cls, v, values):
        if 'YearBuilt' in values and v < values['YearBuilt']:
            raise ValueError('Remodel year cannot be before built year')
        return v
    
    class Config:
        allow_population_by_field_name = True
        schema_extra = {
            "example": {
                "LotFrontage": 65.0,
                "LotArea": 8450,
                "OverallQual": 7,
                "OverallCond": 5,
                "YearBuilt": 2003,
                "YearRemodAdd": 2003,
                "MasVnrArea": 196.0,
                "BsmtFinSF1": 706.0,
                "BsmtFinSF2": 0.0,
                "BsmtUnfSF": 150.0,
                "TotalBsmtSF": 856.0,
                "1stFlrSF": 856,
                "2ndFlrSF": 854,
                "LowQualFinSF": 0,
                "GrLivArea": 1710,
                "BsmtFullBath": 1,
                "BsmtHalfBath": 0,
                "FullBath": 2,
                "HalfBath": 1,
                "BedroomAbvGr": 3,
                "KitchenAbvGr": 1,
                "TotRmsAbvGrd": 8,
                "Fireplaces": 0,
                "GarageYrBlt": 2003,
                "GarageCars": 2,
                "GarageArea": 548,
                "WoodDeckSF": 0,
                "OpenPorchSF": 61,
                "EnclosedPorch": 0,
                "3SsnPorch": 0,
                "ScreenPorch": 0,
                "PoolArea": 0,
                "MiscVal": 0,
                "MoSold": 2,
                "YrSold": 2008,
                "Neighborhood": "CollgCr",
                "BldgType": "1Fam",
                "HouseStyle": "2Story"
            }
        }

class PredictionResponse(BaseModel):
    """Response schema for house price prediction"""
    
    predicted_price: float = Field(..., description="Predicted house price in USD")
    confidence_interval: Optional[Dict[str, float]] = Field(None, description="95% confidence interval")
    model_used: str = Field(..., description="Name of the model used for prediction")
    prediction_id: str = Field(..., description="Unique identifier for this prediction")
    timestamp: str = Field(..., description="Prediction timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "predicted_price": 181500.00,
                "confidence_interval": {
                    "lower": 165000.00,
                    "upper": 198000.00
                },
                "model_used": "random_forest",
                "prediction_id": "pred_123456789",
                "timestamp": "2025-01-11T10:30:00Z"
            }
        }

class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions"""
    
    houses: List[PredictionRequest] = Field(..., description="List of houses to predict")
    
    @validator('houses')
    def validate_batch_size(cls, v):
        if len(v) > 100:  # Limit batch size
            raise ValueError('Batch size cannot exceed 100 houses')
        if len(v) == 0:
            raise ValueError('At least one house must be provided')
        return v

class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions"""
    
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    batch_id: str = Field(..., description="Unique identifier for this batch")
    total_predictions: int = Field(..., description="Number of predictions made")
    timestamp: str = Field(..., description="Batch processing timestamp")

class HealthResponse(BaseModel):
    """Health check response"""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    timestamp: str = Field(..., description="Health check timestamp")
    model_status: Dict[str, str] = Field(..., description="Status of loaded models")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "timestamp": "2025-01-11T10:30:00Z",
                "model_status": {
                    "random_forest": "loaded",
                    "gradient_boosting": "loaded"
                }
            }
        }

class ErrorResponse(BaseModel):
    """Error response schema"""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: str = Field(..., description="Error timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input data provided",
                "details": {
                    "field": "LotArea",
                    "issue": "Value must be greater than 0"
                },
                "timestamp": "2025-01-11T10:30:00Z"
            }
        }

class ModelInfo(BaseModel):
    """Model information schema"""
    
    name: str = Field(..., description="Model name")
    type: str = Field(..., description="Model type")
    status: str = Field(..., description="Model status")
    metrics: Optional[Dict[str, float]] = Field(None, description="Model performance metrics")
    last_trained: Optional[str] = Field(None, description="Last training timestamp")
    
class ModelsResponse(BaseModel):
    """Available models response"""
    
    models: List[ModelInfo] = Field(..., description="List of available models")
    default_model: str = Field(..., description="Default model for predictions")
    timestamp: str = Field(..., description="Response timestamp")