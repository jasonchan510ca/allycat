import os
import sys
# add ../common to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'common'))

from flask import Flask, g, render_template, request, jsonify
import logging
from dotenv import load_dotenv
import time

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# Load environment variables from .env file
load_dotenv()

# Import llama-index and related libraries
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.litellm import LiteLLMEmbedding
from llama_index.core import Settings
from llama_index.llms.litellm import LiteLLM
from my_config import MY_CONFIG
import query_utils as query_utils

app = Flask(__name__)

# Global variables for LLM and index
vector_index = None

initialization_complete = False
def initialize():
    """
    Initialize LLM and Milvus vector database using llama-index.
    This function sets up the necessary components for the chat application.
    """
    global vector_index, initialization_complete
    
    if initialization_complete:
        return
    
    logger_one.info("Initializing LLM and vector database...")
    
    # raise Exception ("init exception test") # debug
    
    try:
        ## embedding model
        Settings.embed_model = LiteLLMEmbedding(
        model_name=MY_CONFIG.EMBEDDING_MODEL,
        )
        print("✅ Using embedding model: ", MY_CONFIG.EMBEDDING_MODEL)
        
        # Setup LLM using LiteLLM
        llm = LiteLLM(
            model=MY_CONFIG.LLM_MODEL,
            temperature=0.1
        )
        print("✅ Using LLM model : ", MY_CONFIG.LLM_MODEL)
        Settings.llm = llm
        
        # Initialize Milvus vector store
        vector_store = MilvusVectorStore(
            uri = MY_CONFIG.DB_URI ,
            dim = MY_CONFIG.EMBEDDING_LENGTH , 
            collection_name = MY_CONFIG.COLLECTION_NAME,
            overwrite=False  # so we load the index from db
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        print ("✅ Connected to Milvus instance: ", MY_CONFIG.DB_URI )
        
        vector_index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store, storage_context=storage_context)
        print ("✅ Loaded index from vector db:", MY_CONFIG.DB_URI )

        logger_one.info("Successfully initialized LLM and vector database")
    
        initialization_complete = True
    except Exception as e:
        initialization_complete = False
        logger_one.error(f"Error initializing LLM and vector database: {str(e)}")
        raise (e)
        # return False
## -------------

## ----
@app.route('/')
def index():
    init_error = app.config.get('INIT_ERROR', '')
    # init_error = g.get('init_error', None)
    return render_template('index.html', init_error=init_error)
## end --- def index():


## -----
@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    
    
    # Get response from LLM
    response = get_llm_response(user_message)
    # print (response)
    
    return jsonify({'response': response})
## end : def chat():


def get_llm_response(message):
    """
    Process the user message and get a response from the LLM.
    Uses the initialized index for semantic search and LLM for response generation.
    """
    global vector_index, initialization_complete
    logger_two.info("Message: " + message)
    
    # Check if LLM and index are initialized
    if vector_index is None or  initialization_complete is None:
        return "System did not initialize. Please try again later."
    
    start_time = time.time()
    response_text = ''
    
    try:
        # raise Exception ("chat exception test") ## debug
        # Create a query engine from the index
        query_engine = vector_index.as_query_engine()
        
        # Query the index
        message = query_utils.tweak_query(message, MY_CONFIG.LLM_MODEL)
        response = query_engine.query(message)
        
        if response:
            response_text = str(response).strip()
        
    except Exception as e:
        logger_one.error(f"Error getting LLM response: {str(e)}")
        response_text =  f"Sorry, I encountered an error while processing your request:\n{str(e)}"
        
    end_time = time.time()
    
    # add timing stat
    response_text += f"\n(time taken: {(end_time - start_time):.1f} secs)"
    logger_two.info("Response: " + response_text)
    return response_text
    
## --- end: def get_llm_response():


## Define a function to set up custom loggers
def setup_logger(name, log_file, level=logging.INFO, format_string=None):
    """Function to setup as many loggers as you want."""
    # Get the logger object
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Define the formatter (use a default if none is provided)
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(format_string)

    # Create a file handler and set its formatter
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(formatter)
    
    # Add the handler to the logger
    logger.addHandler(file_handler)
    
    # Optional: Add a stream handler to also log to the console
    # stream_handler = logging.StreamHandler(sys.stdout)
    # stream_handler.setFormatter(formatter)
    # logger.addHandler(stream_handler)

    return logger
## -- end: def setup_logger()
    

## -------
if __name__ == '__main__':
    # Configure logging
    logger_one = setup_logger(
        'app_flask_logger',
        'workspace/app_flask.log'
    )
    logger_one.info("App starting up...")
    
    # Configure question answer logging
    logger_two = setup_logger(
        'question_answer_logger',
        'workspace/question_answers.log'
    )
    pad = "   ***   "
    logger_two.info(pad + "App started at " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) + pad)

    # Initialize LLM and vector database
    try:
        initialize()
    except Exception as e:
        logging.warning("Starting without LLM and vector database. Responses will be limited.")
        app.config['INIT_ERROR'] = str(e)
        # g.init_error = str(e)
        
    
    # app.run(debug=False)
    PORT = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", debug=False, port=PORT)
## -- end main ----
