
from agents import (
    route_after_research,
    route_after_verification
)


# Test 1: Research error
state = {
    "error": "PDF chunks are missing"
}

assert route_after_research(state) == "report"


# Test 2: Research successful
state = {
    "error": ""
}

assert route_after_research(state) == "verification"


# Test 3: Verification passed
state = {
    "verification_result": True,
    "retry_count": 1,
    "max_retries": 2
}

assert route_after_verification(state) == "report"


# Test 4: Verification failed, retry available
state = {
    "verification_result": False,
    "retry_count": 1,
    "max_retries": 2
}

assert route_after_verification(state) == "research"


# Test 5: Second attempt failed, one retry remains
state = {
    "verification_result": False,
    "retry_count": 2,
    "max_retries": 2
}

assert route_after_verification(state) == "research"


# Test 6: Retry limit reached
state = {
    "verification_result": False,
    "retry_count": 3,
    "max_retries": 2
}

assert route_after_verification(state) == "report"


print("All 6 conditional routing tests passed!")
