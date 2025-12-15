import dotenv 
from langchain.chat_models import ChatOpenAI
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
from state import cvstate
import os
from imageGen import gen_image

class ImageGeneration:
    def __init__(self):
        dotenv.load_dotenv()
        self.llm_name = "gpt4o"
        self.llm = ChatOpenAI(model_name=self.llm_name, 
                               api_key=os.getenv("OPENAI_API_KEY"))

        self.llm = self.llm.bind_tools([gen_image])

        self.system_message = """
        You are an Image Generation Agent.

        Your ONLY responsibility:
        - Generate an image using the gen_image tool when needed.

        Rules:
        - If an image already exists, respond with END.
        - If no image exists, call gen_image with the prompt.
        - Do NOT talk about video.
        """

        
    def generate_image(self, state: cvstate) -> dict:
        messages = state.get("messages", [])

        if not messages:
            messages = [
                SystemMessage(content=self.system_message),
                HumanMessage(content=state["user_query"])
            ]

        response = self.llm.invoke(messages)
        messages.append(response)

        # TOOL EXECUTION
        if response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "gen_image":
                    image_path = gen_image(**tool_call["args"])
                    state["image"] = image_path

        return {"messages": messages, "image": state.get("image")}
