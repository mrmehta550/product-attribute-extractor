# AI Product Attribute Extraction

## Overview

This project implements an AI/NLP pipeline that converts unstructured fashion product descriptions into structured product attributes.

The system extracts:

* Category
* Silhouette
* Fabric
* Neckline
* Sleeve
* Length
* Embellishment
* Color

The extraction pipeline is exposed through a FastAPI endpoint.

---

## Technologies Used

* Python
* FastAPI
* LangChain
* HuggingFace Endpoint
* Qwen2.5-7B-Instruct
* Pydantic

---

## Dataset

A manually labeled dataset containing 100 product descriptions was created.

Attributes include:

* Category
* Silhouette
* Fabric
* Neckline
* Sleeve
* Length
* Embellishment
* Color

---

## API Endpoint

### POST /extract

Input:

{
"description": "Off shoulder satin ball gown with corset bodice and sweep train in royal navy"
}

Output:

{
"category": "Evening Gown",
"silhouette": "Ball Gown",
"fabric": "Satin",
"neckline": "Off Shoulder",
"sleeve": null,
"length": "Sweep Train",
"embellishment": "Corset Bodice",
"color": ["Royal Navy"]
}

---

## Approach

1. Product descriptions are received through FastAPI.
2. LangChain PromptTemplate formats the extraction request.
3. HuggingFace LLM processes the description.
4. PydanticOutputParser converts the response into structured JSON.
5. FastAPI returns structured attributes.

---

## Running the Project

Install dependencies:

pip install -r requirements.txt

Run:

uvicorn model.hf:app --reload

Open:

http://127.0.0.1:8000/docs

---
