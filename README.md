# Baby Care Chatbot API

**Version:** 5.1.0

A secure, context-aware API for a baby care chatbot that leverages real-time baby log data to provide personalized, expert-level advice.

## Overview

This FastAPI application serves as the backend for the BabyAI chatbot. It connects to a Supabase database to manage user data, baby information, and chat history while integrating with a large language model (LLM) to generate intelligent, empathetic responses.

The key feature of this API is its ability to switch between two modes:
1.  **Contextual Mode:** When a user has logged data for their baby (e.g., feedings, sleep, diapers), the API fetches these logs, formats them into a detailed report, and includes them in the prompt to the LLM. This allows the chatbot to provide personalized insights, analyze trends, and offer advice tailored to the baby's specific needs.
2.  **General Mode:** If no baby data is available, the chatbot provides evidence-based, general advice on baby care, development, and health.

All interactions are secured using JWT authentication, and database access is governed by Supabase's Row-Level Security (RLS) to ensure data privacy.

## Tech Stack

*   **Framework:** FastAPI
*   **Authentication:** JWT via FastAPI's `OAuth2PasswordBearer`
*   **Database:** Supabase (PostgreSQL)
*   **LLM Integration:** LangChain with Google Generative AI (Gemini)
*   **Environment Management:** `python-dotenv`
*   **Server:** Uvicorn

## Setup and Installation

### Prerequisites

*   Python 3.8+
*   A Supabase account with a configured database.
*   A Google AI API key.

### Configuration

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    Create a `.env` file in the root directory and add the following variables:
    ```env
    # Supabase credentials
    SUPABASE_URL="your-supabase-project-url"
    SUPABASE_KEY="your-supabase-service-role-key"

    # Google AI API Key
    GOOGLE_API_KEY="your-google-api-key"

    # CORS Origins (comma-separated list of allowed domains)
    CORS_ORIGINS="http://localhost:8081,https://your-frontend-domain.com"

    # (Optional) Specify the model name
    MODEL_NAME="gemini-1.5-flash"
    ```

### Running the Application

To run the server for local development with auto-reloading:
```bash
python main.py
```
The API will be available at `http://localhost:8080`.

## API Endpoints

### `POST /chat`

This is the main endpoint for interacting with the chatbot. It processes the user's question, fetches context if available, and returns the AI's response.

**Request Body:**

*   `question` (str): The user's question or message.
*   `session_id` (Optional[str]): The unique ID for the conversation session. If not provided, a new one is generated.
*   `baby_id` (Optional[str]): The UUID of the baby to fetch logs for. If not provided, the system defaults to the user's most recently added baby.

**Example Request:**
```json
{
  "question": "My baby has been sleeping less than usual. Is this normal?",
  "session_id": "a1b2c3d4-e5f6-7890-1234-567890abcdef",
  "baby_id": "f0e9d8c7-b6a5-4321-fedc-ba9876543210"
}
```

**Response Body:**

*   `response` (str): The chatbot's generated response.
*   `session_id` (str): The session ID for the conversation, which can be used to continue the chat.

**Example Response:**
```json
{
  "response": "I've reviewed the recent logs. It looks like daytime naps have been a bit shorter over the past two days, which might be affecting nighttime sleep. For a 4-month-old, establishing a consistent nap routine can be very helpful...",
  "session_id": "a1b2c3d4-e5f6-7890-1234-567890abcdef"
}
```

**Authentication:**

This endpoint requires a bearer token in the `Authorization` header:
`Authorization: Bearer <your-jwt-token>`

### `GET /`

A root endpoint for health checks.

**Response:**
```json
{
  "message": "Welcome to the BabyAI Chatbot API v5.1. Gerçek zamanlı log destekli /chat endpoint kullanın."
}
```

## How It Works

1.  **Authentication:** The `get_current_user_token` dependency extracts the user's JWT from the request.
2.  **Client Initialization:** The `_get_supabase_auth_client` function in `supabase_tools.py` creates a Supabase client instance that is authenticated with the user's token, ensuring all database queries respect RLS policies.
3.  **Context Fetching:**
    *   The `chat` endpoint determines which baby to use (either from the request or the user's latest).
    *   It calls `get_baby_logs_for_prompt` to fetch and format the baby's recent activities and vital information (name, age).
4.  **Memory Management:** The `_build_memory` function retrieves the last 20 messages from the conversation history to provide short-term memory for the LLM.
5.  **Prompt Selection:**
    *   If baby logs were successfully fetched, `get_context_prompt` is used.
    *   Otherwise, `get_general_prompt` is used for a non-personalized response.
6.  **LLM Invocation:** The request, context, and chat history are combined into a prompt and sent to the Google Gemini model via LangChain.
7.  **History Logging:** The user's question and the AI's response are saved to the `chat_history` table using `add_to_chat_history`.

This context-aware architecture allows the chatbot to function as a knowledgeable and personalized assistant for parents and caregivers.
