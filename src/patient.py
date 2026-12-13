"""
Defines the Patient data model: the structured description of a patient
used for retrieval, hard-filtering, and eligibility checking.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Patient(BaseModel):
    age: int = Field(..., ge=0, le=120)
    sex: Literal["male", "female"]
    conditions: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    notes: str = Field(default="", description="Free-text extra details, e.g. 'not pregnant', 'ECOG 1'")

    def to_search_text(self) -> str:
        """Render the patient as free text for embedding-based trial search."""
        parts = [
            f"{self.age} year old {self.sex}",
            "Conditions: " + ", ".join(self.conditions) if self.conditions else "",
            "Medications: " + ", ".join(self.medications) if self.medications else "",
            self.notes,
        ]
        return "\n".join(p for p in parts if p)
