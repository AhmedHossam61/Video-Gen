import dotenv 
from langchain.chat_models import ChatOpenAI
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
from state import cvstate
import os


class Orchestration:
    def __init__(self):
        dotenv.load_dotenv()
        self.llm_name = "gpt4o"
        self.llm = ChatOpenAI(model_name=self.llm_name, temperature= 0, openai_api_key=os.getenv("OPENAI_API_KEY"))

        self.system_message = """
        You are an Orchestrator Agent.

        Based on the current state, output EXACTLY one token:
        - Image-gen
        - Video-gen
        - END

        Rules:
        - If no image exists → Image-gen
        - If image exists but no video → Video-gen
        - If both exist → END
        """

        
    def orchestrate(self, state : cvstate ) -> dict:
        messages = state.get("messages" , [])

        # to insure that the first message is the system message as an intializer
        if not state.get("messages") :
            
            # sys_message = self.system_message + "usser query is :" + state.get("user_query")
            messages = [ 
                SystemMessage(content=self.system_message),
                HumanMessage(content= state.get("user_query")),
                AIMessage(content = f"note the image is {'provided' if state.get('image') else 'not provided'}")
            ]

        # else: 
        #     messages  = state.get("messages")[-1]
        try:   
            response = self.llm.invoke(messages)
            messages.append(response)
            return {"messages": messages}
        
        except Exception as e:
            messages.append(AIMessage(content="LLM invocation failed"))
            return {"messages": messages}
        

    def router(self, state: cvstate) -> str:
        messages = [
            SystemMessage(content=self.system_message),
            HumanMessage(content=f"""
                State:
                image: {state.get('image')}
                video: {state.get('video')}
                """)
                    ]

        response = self.llm.invoke(messages)
        decision = response.content.strip()

        return decision
