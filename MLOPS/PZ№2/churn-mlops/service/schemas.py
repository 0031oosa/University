from typing import Literal

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]
YesNoService = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """Запись клиента в формате исходного датасета Telco Customer Churn."""
    customerID: str | None = Field(None, description="идентификатор (нужен для обратной связи)")
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=600, description="стаж, месяцев")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoService
    OnlineBackup: YesNoService
    DeviceProtection: YesNoService
    TechSupport: YesNoService
    StreamingTV: YesNoService
    StreamingMovies: YesNoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, le=10_000)
    TotalCharges: float | None = Field(None, ge=0, description="пусто у новых клиентов")

    model_config = {"json_schema_extra": {"example": {
        "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
        "TotalCharges": 29.85}}}


class PredictRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customerID: str | None
    churn_probability: float
    churn: bool


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float
    predictions: list[Prediction]


class FeedbackItem(BaseModel):
    customerID: str
    churn: YesNo = Field(description="фактический исход: ушёл ли клиент")


class FeedbackRequest(BaseModel):
    items: list[FeedbackItem] = Field(min_length=1)
