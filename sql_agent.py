def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn
warnings.filterwarnings('ignore')
from ibm_watsonx_ai.foundation_models import ModelInference
from langchain.agents import AgentType
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from langchain_ibm import ChatWatsonx
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
import argparse

# Set up argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--prompt", type=str, help="The prompt to send to the SQL agent")
args = parser.parse_args()

model_id = 'ibm/granite-4-h-small'

parameters = {
    "max_tokens": 1024,  # this controls the maximum number of tokens in the generated output
    "temperature": 0.2, # this randomness or creativity of the model's responses
    "top_p": 0.95,
    "stop": ["\nObservation"], # the agent runs each tool and writes its result, so the model stops before it would make one up
}
credentials = {
    "url": "https://us-south.ml.cloud.ibm.com"
}

project_id = "skills-network"

model = ModelInference(
    model_id=model_id,
    params=parameters,
    credentials=credentials,
    project_id=project_id
)

llm = ChatWatsonx(watsonx_model=model)
mysql_username = 'root'
mysql_password = 'E8vrzyBbntXDEWcTqNEUyoGy' # Replace with your server connect information
mysql_host = '172.21.244.87' # Replace with your server connect information
mysql_port = '3306' # Replace with your server connect information
database_name = 'Chinook'
mysql_uri = f'mysql+mysqlconnector://{mysql_username}:{mysql_password}@{mysql_host}:{mysql_port}/{database_name}'
db = SQLDatabase.from_uri(mysql_uri)

agent_executor = create_sql_agent(llm=llm, db=db, verbose=True, agent_executor_kwargs={"handle_parsing_errors": "Your reply did not follow the format. If you know the answer, write it on a line that starts with Final Answer:"}, agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION)

# Use the prompt from command line argument
if args.prompt:
    agent_executor.invoke(args.prompt)
else:
    print("Please provide a prompt using --prompt argument")
