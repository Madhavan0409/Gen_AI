# Chapter 14 — Structured Output with Pydantic

Part V · LangChain — source: `Pydantic/pydantic_.ipynb`, `Final_Project/money_mentor_final_project.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> LLMs return prose. Programs need fields. Pydantic defines the fields, their types, and their constraints; `with_structured_output` makes the model fill them; validation rejects anything that does not fit. This is the bridge between a chat model and a reliable application.

## 14.1 Why a schema

Without a schema you parse text with regex and hope:

```python
"Ordered biryani for ₹280 by UPI"
# extract amount, category, payment mode...
```

Without structure you get:

- numbers as strings (`"280"` vs `280`)
- inconsistent categories (`"food"`, `"Food"`, `"meal"`)
- missing fields
- extra commentary wrapped around the JSON
- silent corruption when the format shifts

A schema turns those into explicit, testable failures.

## 14.2 Defining a model

```python
from pydantic import BaseModel, Field

class Expense(BaseModel):
    amount: float = Field(gt=0, description="Amount spent in rupees")
    category: str = Field(description="One of: food, travel, shopping, entertainment, others")
    payment_mode: str = Field(description="cash, upi, or credit card")
```

What Pydantic gives you:

| Feature | Effect |
|---|---|
| Type coercion | `"280"` becomes `280.0` where safe |
| Constraints | `gt=0`, `ge=0, le=100`, `min_length`, regex patterns |
| Defaults | Optional fields can be omitted |
| JSON Schema | Generated automatically for the model |
| Validation errors | Precise path and reason |

Field descriptions are not comments. They are sent to the model as part of the schema and materially change output quality.

## 14.3 `with_structured_output`

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
structured = llm.with_structured_output(Expense)

expense = structured.invoke("Ordered biryani on Swiggy for ₹280, paid by UPI")
print(expense)         # amount=280.0 category='food' payment_mode='upi'
print(expense.amount)  # 280.0  (a float, not a string)
```

How it works under the hood:

1. LangChain converts the Pydantic model to JSON Schema.
2. The provider is asked to return a tool call or JSON matching that schema.
3. The result is parsed back into a Python object.
4. Validation runs; a mismatch raises.

This is provider-dependent. Some models support strict JSON schema; others use function calling; others need a parser and retries. `with_structured_output` hides most of the difference but not all.

## 14.4 In a chain

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract expense details from casual messages. "
               "Category must be exactly one of: food, travel, shopping, entertainment, others."),
    ("human", "{message}"),
])

chain = prompt | llm.with_structured_output(Expense)
expense = chain.invoke({"message": "Auto fare to office, ₹160 cash"})
```

The output is an `Expense`, so downstream code can rely on `expense.amount` being a positive float. No regex, no `float()` conversion, no "what if it says ₹1,60?".

## 14.5 Constraints that encode business rules

```python
from typing import Literal

class HealthCheck(BaseModel):
    score: int = Field(ge=0, le=100, description="Financial health score out of 100")
    status: Literal["Healthy", "Watch out", "Danger"]
    biggest_expense_category: str
    saving_tip: str = Field(description="Single best action, under 20 words")
```

- `ge/le` prevents `score=140` from ever entering your database.
- `Literal` collapses free-text categories into a closed set.
- `Field(description=...)` steers the model.
- Nested models work: an `Invoice` can contain `list[LineItem]`.

Validation is not a suggestion. If the model returns an invalid object, Pydantic raises, and you can retry with the error message.

## 14.6 `PydanticOutputParser`

Older but still useful when structured output is unsupported:

```python
from langchain_core.output_parsers import PydanticOutputParser

parser = PydanticOutputParser(pydantic_object=Product)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the question.\n{format_instructions}"),
    ("human", "Product: {product}\nQuestion: {question}"),
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
```

It appends instructions describing the JSON shape. It is fragile compared with native structured output because the model can still add prose or malform JSON. If you use it, add a repair loop:

```python
try:
    result = chain.invoke(inputs)
except Exception as e:
    result = repair_chain.invoke({**inputs, "error": str(e)})
```

## 14.7 Serialisation

```python
expense.model_dump()          # dict
expense.model_dump_json()     # JSON string
Expense.model_validate_json(s)  # parse + validate
Expense.model_json_schema()     # schema for prompts or docs
```

The repo calls `response.model_dump_json()` to display results. That is the right boundary: keep objects inside the program, serialise only at the edge (API response, database, log).

## 14.8 Batching

```python
inputs = [
    {"product": data, "question": "What is the price of the iPhone 15 Pro Max?"},
    {"product": data, "question": "What is the price of the Galaxy S24 Ultra?"},
]
results = chain.batch(inputs)
```

`batch` is the correct way to process many items: it parallelises and respects provider concurrency better than a manual loop. The repo's Pydantic notebook demonstrates both and shows that `batch` is one call instead of four.

## 14.9 A modelling mistake worth catching

The repo's `Product` model declares `price: str`:

```python
class Product(BaseModel):
    name: str
    price: str          # <- should be float
    description: str
    category: str
```

A price is a number. As a string, `"₹1,29,999"` and `"129999.99"` both pass validation, sorting breaks, and arithmetic requires parsing. If the model returns `"approximately 1.3 lakh"`, the schema accepts it.

Model the **domain**, not the text:

```python
price: float = Field(ge=0, description="Price in INR, numeric only")
currency: Literal["INR", "USD"] = "INR"
```

> **Rule of thumb**
> If you will do arithmetic, sort, or compare on a field, its type must support that operation. Do not let the LLM decide your data types.

## 14.10 Failure modes and repair

| Failure | Cause | Handling |
|---|---|---|
| `ValidationError` | Model returned out-of-range value | Retry with the error text |
| Missing field | Prompt ambiguity | Make the field required, add description |
| Wrong category | Open-ended string | Use `Literal` or an enum |
| Extra prose | Model ignored format instructions | Use native structured output |
| Truncated JSON | `max_tokens` too low | Raise the cap, shorten the schema |

A minimal repair loop:

```python
def extract(message: str, attempts: int = 2) -> Expense:
    error = None
    for _ in range(attempts):
        try:
            prompt_input = {"message": message}
            if error:
                prompt_input["message"] += f"\n\nPrevious attempt failed: {error}"
            return chain.invoke(prompt_input)
        except Exception as exc:
            error = str(exc)
    raise RuntimeError(f"Could not extract expense: {error}")
```

## 14.11 What happens without structured output

- You write brittle regex for values the model already understands.
- A price arrives as `"₹280"` and crashes `sum()`.
- Categories drift (`food`, `Food`, `meal`, `eat out`) and your budget logic silently misses them.
- Invalid scores enter the database because nothing enforced the range.
- Every prompt change risks breaking the parser.

## 14.12 Check yourself

1. Why are `Field` descriptions part of the prompt, not just documentation?
2. What is the difference between `with_structured_output` and `PydanticOutputParser`?
3. Why is `price: str` a modelling bug even when the LLM returns a clean string?
4. How would you enforce "category must be one of five values" at the schema level?
