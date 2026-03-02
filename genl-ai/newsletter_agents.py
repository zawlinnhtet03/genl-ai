from google.adk.agents import LlmAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
import asyncio
import os
import random

from .utility import (save_state_after_agent_callback, 
                      update_agent_state_for_clarification,
                      update_agent_state_for_profile,
                      fetch_page_details, 
                      update_agent_state_planner,
                      writer_before_agent_callback,
                      prepare_verify_pairs,
                      apply_verification_updates,
                      save_user_profile,
                      save_search_results,
                      create_uuid_for_search_results,
                      load_user_profile,         
                      semantic_search_articles,  
                      parse_feedback,              
                      send_newsletter_email,
                      update_agent_state_for_recommender,
                      writer_before_agent_callback, 
                      writer_after_agent_callback,
                      tavily_search
                      )
from .schema import SummaryOutput, NewsletterSections, clarifications_needed, NewsletterOutput, NewsletterProfileOutput
from .prompt import PLANNER_PROMPT, WRITER_INSTRUCTION

class RetryingLiteLLMClient(LiteLLMClient):
    def __init__(
        self,
        num_retries: int | None = None,
        base_delay_s: float | None = None,
        max_delay_s: float | None = None,
        min_delay_s: float | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        super().__init__()

        if num_retries is None:
            num_retries = int(os.getenv("LLM_NUM_RETRIES", "5"))
        if base_delay_s is None:
            base_delay_s = float(os.getenv("LLM_RETRY_BASE_DELAY_S", "1.0"))
        if max_delay_s is None:
            max_delay_s = float(os.getenv("LLM_RETRY_MAX_DELAY_S", "20.0"))
        if min_delay_s is None:
            min_delay_s = float(os.getenv("LLM_RETRY_MIN_DELAY_S", "0"))
        if max_concurrency is None:
            max_concurrency = int(os.getenv("LLM_MAX_CONCURRENCY", "1"))

        self._num_retries = max(0, int(num_retries))
        self._base_delay_s = float(base_delay_s)
        self._max_delay_s = float(max_delay_s)
        self._min_delay_s = float(min_delay_s)
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def acompletion(self, model, messages, tools, **kwargs):
        last_exc: Exception | None = None
        for attempt in range(self._num_retries + 1):
            try:
                async with self._semaphore:
                    return await super().acompletion(
                        model=model,
                        messages=messages,
                        tools=tools,
                        **kwargs,
                    )
            except Exception as e:
                last_exc = e
                if attempt >= self._num_retries:
                    break

                # Rate limits: litellm often throws RateLimitError with Mistral code 1300
                is_rate_limit = (
                    e.__class__.__name__ in {"RateLimitError", "HTTPStatusError"}
                    or "rate limit" in str(e).lower()
                    or "429" in str(e)
                    or "code\":\"1300\"" in str(e)
                )

                delay = min(self._max_delay_s, self._base_delay_s * (2**attempt))
                if is_rate_limit:
                    delay = max(delay, self._base_delay_s)

                delay = max(delay, self._min_delay_s)
                delay = max(0.0, delay + random.uniform(0.0, delay * 0.35))
                await asyncio.sleep(delay)

        raise last_exc  # type: ignore[misc]


MODEL = LiteLlm(
    model=os.getenv("DEFAULT_MODEL", "mistral/mistral-small-latest"),
    api_key=os.getenv("MISTRAL_API_KEY", ""),
    temperature=float(os.getenv("DEFAULT_TEMPERATURE", "0.4")),
    max_tokens=int(os.getenv("DEFAULT_MAX_TOKENS", "2048")),
    llm_client=RetryingLiteLLMClient(),
)

MODEL_WRITER = LiteLlm(
    model=os.getenv("DEFAULT_MODEL", "mistral/mistral-small-latest"),
    api_key=os.getenv("MISTRAL_API_KEY", ""),
    temperature=float(os.getenv("WRITER_TEMPERATURE", os.getenv("DEFAULT_TEMPERATURE", "0.2"))),
    max_tokens=int(os.getenv("WRITER_MAX_TOKENS", "2200")),
    llm_client=RetryingLiteLLMClient(),
)

MODEL_PLANNER = LiteLlm(
    model=os.getenv("DEFAULT_MODEL", "mistral/mistral-small-latest"),
    api_key=os.getenv("MISTRAL_API_KEY", ""),
    temperature=float(os.getenv("PLANNER_TEMPERATURE", os.getenv("DEFAULT_TEMPERATURE", "0.3"))),
    max_tokens=int(os.getenv("PLANNER_MAX_TOKENS", os.getenv("DEFAULT_MAX_TOKENS", "2048"))),
    llm_client=RetryingLiteLLMClient(),
)

# --- Shared State Keys ---
STATE_USER_PROFILE = "profile"
STATE_REFINED_TOPICS = "refined_topics"
STATE_SUMMARIES = "executive_summary" # Using your existing key for summaries

# -----------------------------------------------------------
# 1. Clarification Agent (Unchanged)
# -----------------------------------------------------------

requirement_agent = LlmAgent(
    model=MODEL,
    name="Newsletter_Request_Clarification",
    instruction="""
        You are the request clarification Agent for a weekly Newsletter. 
        Your responsibility is to interact with the user to collect sufficient detail request for the newsletter:
        1. If any ambiguity in the request, please ask questions to understand the detail info about the requests (short vs long for the length; 
            prioritize updates from specific sources (e.g., OpenAI, Google DeepMind, Meta, Anthropic, or academic conferences like NeurIPS); more on technical or 
            business implications; citations for each sentence or each item; professional or informal style ). 
        2. When asking the clarifying questions, please add the number sequence in front of each question and formalize those questions for user easy to read, understand and respond.  
        3. Include the user's answers to generate more personalized and detailed request prompt. Please summarize user's answers to the clarification questions 
            and summarize the updated request and requirements to user. 
        4. The output should be detailed request that addresses all the ambiguity to the planner agent, set it to {detailed_request?} field. If you collect all the   
            answers to the clarification questions, please set request_clarification_done to be true; else, please wait for user's input to the clarification questions.
        """,
    output_key = 'request_clarification',
    output_schema=clarifications_needed,
    after_agent_callback=update_agent_state_for_clarification
)


# -----------------------------------------------------------
# 2. Profile Agent (Updated to check for existing profile)
# -----------------------------------------------------------

prompt_profile = """You are a user profiling agent for a newsletter.

The LAST user message contains:
- user self-description
- user's email
- user's detail request
- Optionally, a list of preferred or trusted sources (e.g. 'openai.com, arxiv.org, anthropic.com').

Task:
1. Attempt to load an **existing profile** using the email via the load_user_profile tool.
2. If a profile exists, use it as the base and only update fields explicitly mentioned in the LAST user message (e.g., new request details or sources).
3. If no profile exists, infer all fields (email, technical_level, preferred_sources, detailed_request) from the message.
4. Call the save_user_profile tool with the final, merged JSON to persist it for future runs.

5. Return ONLY valid JSON (no prose). Example:

{
    "email": "user@company.com",
  "technical_level": "expert",
  "preferred_sources": ["openai.com", "arxiv.org"],
  "detailed_request": "..."
}
"""


profile_agent = LlmAgent(
    model=MODEL,
    name="personal_profile_agent",
    instruction=prompt_profile,
    tools=[save_user_profile, load_user_profile], 
    output_key = STATE_USER_PROFILE,
    # 💥 DELETE THIS LINE: output_schema=NewsletterProfileOutput, 
    after_agent_callback=update_agent_state_for_profile,
)

# -----------------------------------------------------------
# 3. Historical Recommender Agent (NEW)
# -----------------------------------------------------------

historical_recommender_agent = LlmAgent(
    name="HistoricalRecommenderAgent",
    model=MODEL,
    description="Adjusts the user's topics to include novelty and drift based on related articles in the vector database.",
    tools=[semantic_search_articles],
    instruction=f"""
You are the Historical Recommender. Your goal is to slightly modify the user's
topic list (from profile['detailed_request']) to prevent stagnation and introduce related, novel concepts for today's search.

Inputs from state:
- The user profile in state["{STATE_USER_PROFILE}"]

Task:
1. Analyze the user's current interests and detailed request from the profile.
2. Suggest 1-2 new, related topics that would introduce novelty but remain relevant.
3. Combine these 1-2 new topics with the existing request/topics.
4. Output ONLY the refined detailed request as a JSON object, keeping the original structure but with enriched topics/queries for the Planner Agent.

Return ONLY a JSON object that matches the structure of the detailed request:
{{
  "detailed_request_updated": "Original request text, now enhanced with 1-2 related, novel concepts, e.g., '... (and include Model Drift as a topic).'"
}}
""",
    output_key=STATE_REFINED_TOPICS,
    after_agent_callback=update_agent_state_for_recommender,
)


# -----------------------------------------------------------
# 4. Planner Agent 
# -----------------------------------------------------------

planner_agent = LlmAgent(
    model=MODEL_PLANNER,
    name="Newsletter_Planner",
    instruction=PLANNER_PROMPT,
    output_schema= NewsletterSections,
    after_agent_callback=update_agent_state_planner,
    output_key = 'plan',
    )


# -----------------------------------------------------------
# 5. Executive Search Agent 
# -----------------------------------------------------------

# executive_search_agent = LlmAgent(
#     name="executive_search_agent",
#     model=MODEL,
#     instruction=""" You have the below request from user: 
#         {detailed_request}

#         You are a search assistant, the first step of the executive summary agent.

#         GOAL:
#         For each topic below, perform a Google Search (using the google_search tool) to find up to **1** highly relevant result from the date range specified in the request**.

#         HOW TO USE google_search:
#         - When you call the `google_search` tool, always:
#           - Use the topic string as the query.
#           - Constrain results to the date range specified in the request (for example by using a
#             recency / date filter such as `recency_days: 14` if the tool supports it,
#             or by adding suitable time filters to the query like "past 14 days" if the user is interested in the last two weeks' update).
#         - After you get search results, infer `publish_date` from the page
#           (snippet or content), and **discard** any result beyond the date range of request.

#         For each topic, return a JSON array where each item includes:
#             - topic: the topic string (include the time window, e.g. "LLM safety updates (last 14 days)")
#             - title: the title or snippet of the result  
#             - url: the URL of the result  
#             - publish_date: the publish date inferred from the page (ISO if possible)
#             - uuid: unique identification for each result
#             - short_summary: a short summary of the web page

#         Here are the topics to search:
#         {search_queries}

#         OUTPUT RULES:
#         - Make sure your output is **valid JSON only** (no extra commentary),
#           and **only keep results within the last several days according to the request**.
#         """,
#     tools=[google_search],
#     output_key="search_results_executive",
#     after_model_callback=create_uuid_for_search_results,
#     after_agent_callback=save_search_results,
# )

executive_search_agent = LlmAgent(
    name="executive_search_agent",
    model=MODEL,
    instruction="""Today is {current_date?}. You have the below request from user: 
        {detailed_request}
        Preferred source domains from profile are in {profile}. If present, prioritize and include results from those domains.
        You are a search assistant, the first step of the executive summary agent. For each topic below, perform a web search (using the tavily_search tool) 
        to have up to **1** relevant search results. Then, return a JSON array where each item include:
            - topic: the topic string (please do include the date range in the topic)
            - title: the title or snippet of the result  
            - url: the URL of the result  
            - publish_date: the publish date infurred from the page
            - uuid: unique identification for each result
            - short_summary: summary of the web page

        Here are the topics to search:
        {search_queries}
        Make sure your output is **valid JSON only** (no extra commentary, only keep those within the date range of interest).
        """,
    tools=[tavily_search],
    output_key="search_results_executive",
    after_model_callback=create_uuid_for_search_results,
    after_agent_callback=save_search_results,
)
# -----------------------------------------------------------
# 6. Executive Fetch Agent 
# -----------------------------------------------------------

executive_fetch_agent = LlmAgent(
    name="executive_fetch_agent",
    model=MODEL,
    instruction="""
        Today is {current_date?}
        You are a wetsite url fetch assistant. For each webpage below, perform a content fecth (using the fetch_page_details tool). 
        Then, return a JSON array where each item includes (can just return the results from tool call):
            - topic
            - google_title
            - url
            - uuid: unique identification for each result, same to the uuid from search agent for reference
            - final_url
            - canonical_url
            - page_title (from the page `<title>` tag)
            - summary: first paragraph (or first few sentences)
            - full_text: the entire text of the webpage

        Here are the webpages to fetch:
        {search_results_executive}
        Make sure your output is **valid JSON only** (no extra commentary).
        """,
    tools=[fetch_page_details],
    output_key="fetch_results_executive",
    after_agent_callback=save_state_after_agent_callback,
)


# -----------------------------------------------------------
# 7. Executive Summary Agent 
# -----------------------------------------------------------

executive_summary_agent = LlmAgent(
    name="executive_summary_agent",
    model=MODEL,
    instruction="""
        Today is {current_date?}
        {executive_summary_agent_prompt?}
        You are an AI research summarizer. You will get  a JSON list of objects below, 
        each containing a 'topic', 'title', 'final_url', 'uuid', and 'full_text' (the entire text of a webpage). 
        Your job is to o produce a clear, concise summary for each page's full_text.
        Input list : {fetch_results_executive}
        After calling the tool, return a JSON list of dictionaries, each with:
        - topic (string)
        - title (string)
        - final_url (string)
        - uuid: unique identification for each result, same to the uuid from fetch agent for reference
        - publish_date
        - summary (string) — summarizing the full_text in your own words
        - also set 'summary_done' to be True

        Respond with **only valid JSON**, no extra text.
        """,
    output_key="executive_summary",
    output_schema=SummaryOutput,
    after_agent_callback=save_state_after_agent_callback
)

def exit_loop(tool_context: ToolContext):
    """
    Signal to the LoopAgent that verification is complete and
    we can stop iterating. This is used as a tool by Newsletter_Verifier.
    """
    tool_context.actions.escalate = True
    return {"status": "loop_ended"}


# -----------------------------------------------------------
# 8. Newsletter Writer 
# -----------------------------------------------------------

NewsletterWriter = LlmAgent(
    name="NewsletterWriter",
    model=MODEL_WRITER,
    instruction=WRITER_INSTRUCTION,
    output_key="newsletter_result",
    before_agent_callback=writer_before_agent_callback,
    after_agent_callback=writer_after_agent_callback,
)

# -----------------------------------------------------------
# 9. Verification Agent 
# -----------------------------------------------------------

verification_agent = LlmAgent(
    name="Newsletter_Verifier",
    model=MODEL,
    instruction="""
You are a precise verification assistant. You will be given a list of sentences and references from the source documents.

For each sentence:
- Output an object with:
  - sentence (string)
  - uuid (string)
  - accuracy_or_not (true/false)
  - modified_version (string)
  - justification (string)

Rules for `modified_version`:
- If accuracy_or_not is true and no change is needed, set modified_version to be EXACTLY the original sentence.
- If accuracy_or_not is false, set modified_version to a conservative corrected version.
- Never use null for modified_version; always return a string.

Input:
{verification_pairs}

OUTPUT FORMAT:
Return ONLY valid JSON, with this exact object shape:
{
    "VerificationOutput": [
        {
            "sentence": "...",
            "uuid": "...",
            "accuracy_or_not": true,
            "modified_version": "...",  // original or corrected sentence
            "justification": "..."
        }
    ]
}

Do not return prose, markdown, or code fences. If uncertain, still return the JSON object above with best-effort values.

Legacy example (also acceptable internally):
[
  {
    "sentence": "...",
    "uuid": "...",
    "accuracy_or_not": true,
    "modified_version": "...",  // original or corrected sentence
    "justification": "..."
  }
]
    """,
    output_key="verification_result",
    before_agent_callback=prepare_verify_pairs,
    after_agent_callback=apply_verification_updates,
    tools=[exit_loop],
)


# -----------------------------------------------------------
# 10. newsletter_dispatcher Agent (NEW)
# -----------------------------------------------------------


newsletter_dispatcher = LlmAgent(
    model=MODEL,
    name="newsletter_dispatcher",
    description=(
        "Converts newsletter json to HTML and sends it to an email using "
        "the tool of send_newsletter_email."
    ),
    instruction=(
        "Today is {current_date?}"
        "You MUST:\n"
        "1. Call send_newsletter_email exactly once.\n"
        "2. Resolve recipient email from profile.email (use {profile} to find it).\n"
        "3. If profile.email is missing, return a JSON object with status='skipped_missing_email' and do not call tools.\n"
        "4. Pass to_email, subject, and the newsletter json in {newsletter_updated}.\n"
        "Return ONLY the tool call result.\n"
    ),
    tools=[send_newsletter_email],
)
# -----------------------------------------------------------
# 11. Feedback Agent (NEW)
# -----------------------------------------------------------

feedback_agent = LlmAgent(
    name="FeedbackAgent",
    model=MODEL,
    description="Interprets user feedback and updates preferences in the profile for future runs.",
    tools=[parse_feedback, save_user_profile], # Must include both parsing and saving tools
    instruction=f"""
You are the FeedbackAgent for the newsletter.

The LAST user message contains free-text feedback about the newsletter.
Also available in state is the current profile: state["{STATE_USER_PROFILE}"].

Steps:
1. You MUST call parse_feedback with this exact argument name:
    parse_feedback(raw_feedback="<entire last user message>").
2. Combine the parsed feedback with the existing profile to update fields like technical_level, preferred_sources, or the detailed_request.
   *Example: If feedback says "too technical," reduce the technical_level.*
3. Call save_user_profile(updated_profile) to persist these changes for the next run.
4. Return ONLY the updated profile as JSON.

If no meaningful feedback is present, just return the unchanged profile.
""",
    output_key=STATE_USER_PROFILE,
)