from typing import Any, Dict , List
from langchain_core.messages import Anymessage 


class cvstate:

    messages: List[Anymessage]
    image: {Dict[str, Any]}
    # image: {Dict[str, str]}
    video:str
    user_query: Dict[str, Any]