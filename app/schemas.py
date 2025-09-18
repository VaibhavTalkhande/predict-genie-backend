from typing import List, Optional, Annotated
from pydantic import BaseModel, Field
from annotated_types import Ge, Len

# -----------------------------
# Common Types
# -----------------------------
NonNegFloat = Annotated[float, Ge(0)]
NonEmptyFloatList = Annotated[List[NonNegFloat], Len(min_length=1)]


# -----------------------------
# Competitor Dataset Schemas
# -----------------------------
class CompetitorProduct(BaseModel):
    current_price: NonNegFloat = Field(..., description="Current product price (>=0)")
    competitor_prices: NonEmptyFloatList = Field(..., description="List of competitor prices (>=0)")
    category: str
    optimal_price: Optional[NonNegFloat] = Field(None, description="Target label (for training only)")


class CompetitorPredictItem(BaseModel):
    current_price: NonNegFloat
    competitor_prices: NonEmptyFloatList
    category: str


class CompetitorPredictBatch(BaseModel):
    items: List[CompetitorPredictItem]


# -----------------------------
# Kaggle Dataset Schemas
# -----------------------------
class KaggleProduct(BaseModel):
    actual_price: Optional[str] = Field(None, description="Original product price")
    price: Optional[str] = Field(None, description="Sometimes dataset uses 'price' instead of actual_price")
    discounted_price: Optional[str] = None
    discount_percentage: Optional[str] = None
    rating: Optional[str] = None
    stars: Optional[str] = None
    rating_count: Optional[str] = None
    reviews: Optional[str] = None
    category: Optional[str] = None
    product_name: Optional[str] = None

    def resolve(self):
        """Resolve flexible fields into consistent ones for model processing"""
        resolved = {}
        # Prefer actual_price, fallback to price
        resolved["actual_price"] = self.actual_price or self.price
        resolved["discounted_price"] = self.discounted_price or resolved["actual_price"]
        resolved["discount_percentage"] = self.discount_percentage
        resolved["rating"] = self.rating or self.stars
        resolved["rating_count"] = self.rating_count or self.reviews
        resolved["category"] = self.category
        resolved["product_name"] = self.product_name
        return resolved

class KagglePredictBatch(BaseModel):
    items: List[KaggleProduct]


class PredictItem(BaseModel):
    current_price: float
    competitor_prices: List[float]
    category: str

# Batch is just a list of PredictItem
PredictBatch = List[PredictItem]