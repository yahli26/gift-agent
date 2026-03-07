# --- Budget Sentinel Values ---
UNLIMITED_BUDGET = -1          # Internal representation for "no limit"
UNLIMITED_THRESHOLD = 1000    # Values >= this are treated as unlimited

# --- Validation Constants ---
MAX_RELATIONSHIP_CHARS = 50
MAX_GENDER_CHARS = 20
MAX_BUDGET_DIGITS = 12
MAX_HOBBIES_CHARS = 500
MIN_HOBBIES_CHARS = 12
MIN_HOBBIES_WORDS = 4
MIN_FEEDBACK_CHARS = 15
MIN_FEEDBACK_WORDS = 5
MIN_BUDGET_VALUE = 5

# --- Refinement Prompt ---
REFINE_PROMPT = (
    "Was I on the right track? Tell me a number to find similar gifts, "
    "or describe what to change \U0001f504"
)

# =============================================================================
# LLM Prompt Templates
# =============================================================================

KEYWORD_EXTRACTION_PROMPT = (
    'Extract exactly 3 specific, distinctive keywords from: "{text}"\n'
    "Preserve the unique details and specific interests, not generic categories.\n"
    "Focus on searchable terms that directly relate to the activities mentioned.\n"
    "Return only comma-separated keywords in English.\n"
    'Example: "loves Italian cooking and vintage sci-fi films" '
    "→ Italian cuisine, vintage sci-fi, pasta making"
)

GIFT_REASONING_PROMPT = (
    'The user is looking for a gift. Their interests: "{hobbies}".\n'
    'We found this product: "{title}" — {description}\n\n'
    "Write a friendly, personalized 1-2 sentence explanation of why "
    "this gift is a great match for them. Be specific and reference their interests. "
    "Do NOT mention other products."
)

# =============================================================================
# Interviewer Messages
# =============================================================================

MSG_ASK_RELATIONSHIP = (
    "Hey there! I'd love to help you find the perfect gift.\n\n"
    "**To get started, could you tell me who the lucky recipient is?**\n\n"
    "For example: *girlfriend, boyfriend, dad, mom, brother, friend...*"
)

MSG_ASK_GENDER = "Great! 👤 **Who is the gift for? Woman, Man, or all genders?**"

MSG_ASK_HOBBIES = (
    "🎯 Now for the fun part!\n\n"
    "**Tell me about the recipient's hobbies and interests.**\n\n"
    "For example: *'loves cooking, watches sci-fi shows, "
    "and recently picked up running'*\n\n"
    "_(Max {max_chars} characters)_"
)

MSG_ASK_BUDGET = (
    "Almost there! 💰 **What's your budget?**\n\n"
    "You can enter a specific amount, or just type **no** if there's no limit."
)

# =============================================================================
# Presenter Messages
# =============================================================================

MSG_RESULTS_INTRO = (
    "Here are some great options I found for you! 🎁 "
    "Just a quick heads-up: Amazon prices love to bounce around, "
    "so the exact price might look a little different when you click through."
)

MSG_NO_RESULTS_FINAL = (
    "😕 I couldn't find gifts matching your criteria even after adjusting.\n\n"
    "Click **🔄 Start Over** to begin a fresh search with different criteria!"
)

MSG_NO_RESULTS_RETRY = (
    "😕 I couldn't find gifts matching your criteria even after adjusting.\n\n"
    "Would you like to tell me about different hobbies or interests?"
)

# =============================================================================
# Feedback / Refiner Messages
# =============================================================================

MSG_BUDGET_INCREASED = "💰 Budget increased to **{display}**! Searching again..."

MSG_BUDGET_ALREADY_UNLIMITED = (
    "Your budget is already unlimited! 💸 "
    "Try describing what you'd like differently."
)

MSG_ADD_HOBBIES_PROMPT = (
    "🎯 Sure! Tell me about additional hobbies or interests "
    "you'd like me to search for."
)

MSG_ADD_HOBBIES_BLOCKED = (
    "You've already added new hobbies this session. 😊 "
    "Try adjusting your budget or describing what you want differently!"
)

MSG_REFINE_EXHAUSTED = (
    "I've already refined the search once this session. 😊\n\n"
    "You can click **🔄 Start Over** to begin a fresh search "
    "with different criteria!"
)

MSG_SIMILAR_SEARCH = "Great choice! 🔍 Finding more gifts similar to **{title}**..."

MSG_SHORT_FEEDBACK = (
    "Could you give me a bit more detail? "
    "A few words about what you're looking for will help me find better matches! 🎯"
)

MSG_EMPTY_HOBBIES = "Please describe at least one hobby or interest! 🎯"

MSG_SHORT_HOBBIES = (
    "Is this a secret code? 🕵️‍♂️ I'd love to crack it, "
    "but I need a few more clues to find the perfect gift match. "
    "Tell me a bit more!"
)

MSG_BUDGET_TOO_LOW = "The minimum budget is ${min_value}. Please enter a higher amount."

MSG_BUDGET_PARSE_ERROR = (
    "I couldn't understand the budget. "
    "Please enter a number (e.g. `200`) or type **no** for no limit."
)

MSG_BUDGET_EXPANDING = (
    "🔄 No results found within ${current:.0f}. "
    "Expanding budget to {display} and searching again..."
)

# =============================================================================
# Keyword Maps (NO AI – manual matching only)
# =============================================================================

RELATIONSHIP_MAP: dict[str, list[str]] = {
    "parent":  ["parent", "mother", "father", "dad", "mom", "mum", "mama", "papa",
                "mommy", "daddy", "stepmom", "stepdad", "stepmother", "stepfather"],
    "couple":  ["couple", "girlfriend", "boyfriend", "partner", "lover", "wife",
                "husband", "fiancé", "fiancée", "fiance", "fiancee", "spouse",
                "soulmate", "significant other", "bae", "sweetheart", "darling"],
    "family":  ["grandfather", "grandmother", "family", "sister", "brother",
                "cousin", "bro", "sis", "grandpa", "grandma", "granny", "gramps",
                "uncle", "aunt", "auntie", "nephew", "niece", "son", "daughter",
                "stepdaughter", "stepson", "stepbrother", "stepsister",
                "grandson", "granddaughter", "in-law", "mother-in-law",
                "father-in-law", "brother-in-law", "sister-in-law"],
    "friend":  ["friend", "buddy", "colleague", "coworker", "mate", "pal",
                "bestie", "best friend", "roommate", "flatmate", "housemate",
                "classmate", "teammate", "neighbor", "acquaintance", "boss",
                "mentor", "teacher"],
}

GENDER_MAP: dict[str, list[str]] = {
    "man":   ["man", "men", "boy", "male", "guy", "gentleman", "dude", "he", "him"],
    "woman": ["women", "woman", "lady", "girl", "female", "gal", "she", "her"],
}

# --- Relationship → Gender inference ---
RELATIONSHIP_GENDER_INFERENCE: dict[str, str] = {
    "girlfriend": "woman", "wife": "woman", "mother": "woman",
    "mom": "woman", "mum": "woman", "mama": "woman", "mommy": "woman",
    "grandmother": "woman", "grandma": "woman", "granny": "woman",
    "sister": "woman", "sis": "woman", "aunt": "woman", "auntie": "woman",
    "niece": "woman", "daughter": "woman", "stepdaughter": "woman",
    "stepmom": "woman", "stepmother": "woman", "stepsister": "woman",
    "fiancée": "woman", "fiancee": "woman",
    "mother-in-law": "woman", "sister-in-law": "woman",
    "granddaughter": "woman",
    "boyfriend": "man", "husband": "man",
    "father": "man", "dad": "man", "papa": "man", "daddy": "man",
    "grandfather": "man", "grandpa": "man", "gramps": "man",
    "brother": "man", "bro": "man", "uncle": "man",
    "nephew": "man", "son": "man", "stepson": "man",
    "stepdad": "man", "stepfather": "man", "stepbrother": "man",
    "fiancé": "man", "fiance": "man",
    "father-in-law": "man", "brother-in-law": "man",
    "grandson": "man",
}