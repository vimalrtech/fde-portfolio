"""The extraction target: a strict invoice schema.

The whole project turns a messy invoice *text* into this exact JSON. Having one
strict schema is what makes the task gradeable and what a small model has to be
taught - base instruct models tend to get the shape *almost* right (extra prose,
missing fields, a date in the wrong format), and that "almost" is exactly what
fine-tuning fixes.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

SCALAR_FIELDS = ("invoice_number", "invoice_date", "vendor_name", "currency",
                 "subtotal", "tax_amount", "total_amount")
MONEY_FIELDS = ("subtotal", "tax_amount", "total_amount")


class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float
    amount: float


class Invoice(BaseModel):
    invoice_number: str
    invoice_date: str = Field(description="ISO date, YYYY-MM-DD")
    vendor_name: str
    currency: str = Field(description="3-letter ISO code, e.g. EUR")
    subtotal: float
    tax_amount: float
    total_amount: float
    line_items: list[LineItem] = Field(default_factory=list)


# A compact JSON Schema string we paste into the prompt so the model knows the
# exact field names and types to produce.
SCHEMA_PROMPT = """{
  "invoice_number": string,
  "invoice_date": string (YYYY-MM-DD),
  "vendor_name": string,
  "currency": string (3-letter ISO, e.g. EUR),
  "subtotal": number,
  "tax_amount": number,
  "total_amount": number,
  "line_items": [{"description": string, "quantity": integer,
                  "unit_price": number, "amount": number}]
}"""
