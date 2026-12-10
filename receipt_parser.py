import base64
from datetime import date
from io import BytesIO

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from PIL import Image
from pypdf import PdfReader

from prompts import expense_parser_prompt
import pypdfium2 as pdfium


def pdf_page_to_data_url(file_bytes: bytes, page_index: int = 0) -> str:
    pdf = pdfium.PdfDocument(file_bytes)
    try:
        page = pdf[page_index]
        bitmap = page.render(scale=2.0)
        pil_image = bitmap.to_pil().convert("RGB")
        pil_image.thumbnail((1600, 1600))
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"
    finally:
        pdf.close()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text).strip()


def image_to_data_url(file_bytes: bytes) -> str:
    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    # Resize large phone photos slightly to keep uploads fast and clean
    image.thumbnail((1600, 1600))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def parse_uploaded_receipt(
    text_llm: ChatGroq,
    vision_llm: ChatGroq,
    file_name: str,
    file_bytes: bytes,
    parsed_expense_cls,
):
    parser = PydanticOutputParser(pydantic_object=parsed_expense_cls)
    today_str = date.today().isoformat()
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        pdf_text = extract_text_from_pdf(file_bytes)
        if pdf_text:
            prompt_with_format = expense_parser_prompt.partial(
                format_instructions=parser.get_format_instructions()
            )
            chain = prompt_with_format | text_llm | parser
            return chain.invoke({
                "current_date": today_str,
                "user_input": f"Bill filename: {file_name}\n\n{pdf_text[:6000]}",
            })

    # Fallback for scanned/image PDFs: render page 1 to an image and run vision extraction
        data_url = pdf_page_to_data_url(file_bytes, page_index=0)
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        f"Today's date is {today_str}. Extract the bill details from this receipt page.\n"
                        f"{parser.get_format_instructions()}"
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                },
            ]
        )
        response = vision_llm.invoke([message])
        return parser.parse(response.content)

    # Image / phone camera capture path
    data_url = image_to_data_url(file_bytes)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    f"Today's date is {today_str}. Extract the bill details from this receipt photo.\n"
                    f"{parser.get_format_instructions()}"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": data_url},
            },
        ]
    )
    response = vision_llm.invoke([message])
    return parser.parse(response.content)