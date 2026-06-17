from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import CSVLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser,PydanticOutputParser
from pydantic import BaseModel
from typing import List, Optional
from fastapi import FastAPI, HTTPException

load_dotenv()

app = FastAPI(title="AI Product Attribute Extractor API")

class ProductAttributes(BaseModel):
    category: Optional[str] = None
    silhouette: Optional[str] = None
    fabric: Optional[str] = None
    neckline: Optional[str] = None
    sleeve: Optional[str] = None
    length: Optional[str] = None
    embellishment: Optional[str] = None
    color: List[str] = []
    
parser = PydanticOutputParser(
    pydantic_object=ProductAttributes
)
prompt = PromptTemplate(
    template="""
You are an information extraction system.

Extract the following attributes from the product description.

Return ONLY valid JSON in this exact format:

{{
    "category": null,
    "silhouette": null,
    "fabric": null,
    "neckline": null,
    "sleeve": null,
    "length": null,
    "embellishment": null,
    "color": []
}}

Rules:
- Return JSON only.
- No explanation.
- No markdown.
- No reasoning.
- Use null if attribute is missing.
- color must always be a list.

Description:
{description}
""",
    input_variables=["description"],
)
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.001,
    huggingfacehub_api_token=os.getenv("HF_TOKEN")
)
model = ChatHuggingFace(llm=llm)
loader = CSVLoader(file_path="dataset.csv")
docs= loader.load()
description = docs[0].page_content
chain = prompt | model | parser
# result = chain.invoke({ "description": "Velvet winter formal dress with square neckline and puff sleeves and dress color will be black" })
# print(result)
class ExtractionRequest(BaseModel):
    description: str


@app.post("/extract", response_model=ProductAttributes)
async def extract_attributes(request: ExtractionRequest):
    if not request.description.strip():
        raise HTTPException(status_code=400, detail="Description text cannot be empty.")
    
    try:
        result = chain.invoke({
            "description": request.description
        })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction pipeline failed: {str(e)}")

# Optional local execution block
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
