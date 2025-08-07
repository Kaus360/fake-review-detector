# Tracks last input to simulate 'reset on new text'
def reset_input(state):
    state["last_text"] = ""
    return state
